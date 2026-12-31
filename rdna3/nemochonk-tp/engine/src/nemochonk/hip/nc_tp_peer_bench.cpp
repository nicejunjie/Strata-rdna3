// Isolated direct peer-VRAM read test for a 6 KiB TP2 message (one CTA, separate output).
#include "cuda_runtime.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
__device__ __forceinline__ uint32_t ld_vol(const uint32_t* p) {
    return *reinterpret_cast<const volatile uint32_t*>(p);
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
}
__device__ __forceinline__ bool wait_flag(const uint32_t* p, uint32_t target, uint32_t* err) {
    uint32_t it = 0;
    while ((int32_t)(ld_vol(p) - target) < 0) {
        __nanosleep(32);
        if ((++it & 4095u) == 0u && it > (1u << 20)) { atomicAdd(err, 1u); return false; }
    }
    __threadfence_system();
    return true;
}
__global__ void k_peer_ar(const uint4* local, const uint4* peer, uint4* out, int nv4,
                          uint32_t* my_flag, const uint32_t* peer_flag,
                          uint32_t* d_seq, uint32_t* d_err) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t s = *d_seq + 1u; *d_seq = s; s_seq = s;
        st_rel(my_flag, s);
        wait_flag(peer_flag, s, d_err);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nv4; i += blockDim.x) {
        const uint4 a = local[i];
        const volatile uint32_t* ps = reinterpret_cast<const volatile uint32_t*>(peer + i);
        out[i] = make_uint4(a.x + ps[0], a.y + ps[1], a.z + ps[2], a.w + ps[3]);
    }
}
// Producer-style: every CTA writes its slice of local partial into a ring slot,
// fences, bumps a counter; the last CTA waits for peer flag and reads the peer's
// ring slot via direct peer-VRAM loads, then writes the sum to a separate output.
__global__ void k_peer_multi(const uint4* local_src, uint4* my_ring, const uint4* peer_ring,
                             uint4* out, int nv4, uint32_t* my_flag, const uint32_t* peer_flag,
                             uint32_t* d_seq, uint32_t* d_counter, uint32_t* d_err, int sys_fence) {
    __shared__ int s_last;
    const int g = gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nv4; i += blockDim.x * g)
        my_ring[i] = local_src[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        if (sys_fence) __threadfence_system(); else __threadfence();
        const uint32_t old = atomicAdd(d_counter, 1u);
        s_last = (old == (uint32_t)g - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    if (threadIdx.x == 0) {
        *d_counter = 0u;
        const uint32_t s = *d_seq + 1u;
        *d_seq = s;
        st_rel(my_flag, s);
        wait_flag(peer_flag, s, d_err);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nv4; i += blockDim.x) {
        const uint4 a = my_ring[i];
        const volatile uint32_t* ps = reinterpret_cast<const volatile uint32_t*>(peer_ring + i);
        out[i] = make_uint4(a.x + ps[0], a.y + ps[1], a.z + ps[2], a.w + ps[3]);
    }
}
__global__ void k_fill(uint32_t* p, int n, uint32_t v) {
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) p[i] = v + (uint32_t)i;
}
int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    const int N32 = 3072 / 2;
    const int nv4 = N32 / 4;
    check(cudaSetDevice(0), "set0");
    cudaError_t pe = cudaDeviceEnablePeerAccess(1, 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) check(pe, "peer0");
    check(cudaSetDevice(1), "set1");
    pe = cudaDeviceEnablePeerAccess(0, 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) check(pe, "peer1");
    uint32_t* h_flags = nullptr;
    check(cudaSetDevice(0), "set0");
    check(cudaHostAlloc((void**)&h_flags, 4096, cudaHostAllocMapped | cudaHostAllocPortable), "flags");
    std::memset(h_flags, 0, 4096);
    uint32_t* df[2] = {nullptr, nullptr};
    check(cudaHostGetDevicePointer((void**)&df[0], h_flags, 0), "get0");
    check(cudaSetDevice(1), "set1");
    check(cudaHostGetDevicePointer((void**)&df[1], h_flags, 0), "get1");
    uint32_t *dl[2] = {}, *dout[2] = {}, *dseq[2] = {}, *derr[2] = {};
    cudaStream_t s[2] = {};
    cudaEvent_t e0[2] = {}, e1[2] = {};
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        check(cudaMalloc(&dl[r], (size_t)N32 * 4), "local");
        check(cudaMalloc(&dout[r], (size_t)N32 * 4), "out");
        check(cudaMalloc(&dseq[r], 4), "seq");
        check(cudaMalloc(&derr[r], 4), "err");
        check(cudaMemset(dseq[r], 0, 4), "zseq");
        check(cudaMemset(derr[r], 0, 4), "zerr");
        check(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking), "stream");
        check(cudaEventCreate(&e0[r]), "e0");
        check(cudaEventCreate(&e1[r]), "e1");
        k_fill<<<32, 256, 0, s[r]>>>(dl[r], N32, r ? 100u : 1u);
        check(cudaStreamSynchronize(s[r]), "fill");
    }
    for (int i = 0; i < 10; ++i)
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            k_peer_ar<<<1, 512, 0, s[r]>>>((const uint4*)dl[r], (const uint4*)dl[r ^ 1],
                                          (uint4*)dout[r], nv4, df[r], df[r ^ 1], dseq[r], derr[r]);
        }
    for (int r = 0; r < 2; ++r) check(cudaStreamSynchronize(s[r]), "warm");
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
    for (int i = 0; i < iters; ++i)
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            k_peer_ar<<<1, 512, 0, s[r]>>>((const uint4*)dl[r], (const uint4*)dl[r ^ 1],
                                          (uint4*)dout[r], nv4, df[r], df[r ^ 1], dseq[r], derr[r]);
        }
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
    std::vector<uint32_t> out0(N32), out1(N32);
    float ms[2] = {0, 0};
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        check(cudaStreamSynchronize(s[r]), "sync");
        check(cudaEventElapsedTime(&ms[r], e0[r], e1[r]), "elapsed");
        check(cudaMemcpy(r == 0 ? out0.data() : out1.data(), dout[r], (size_t)N32 * 4, cudaMemcpyDeviceToHost), "d2h");
    }
    int bad = 0;
    for (int i = 0; i < N32; ++i) {
        const uint32_t exp = 101u + 2u * (uint32_t)i;
        if (out0[i] != exp || out1[i] != exp) ++bad;
    }
    std::printf("peer-read AR: iters=%d gpu0_us=%.2f gpu1_us=%.2f bad=%d\n",
                iters, 1000.0 * ms[0] / iters, 1000.0 * ms[1] / iters, bad);
    // Multi-CTA producer-style peer ring test, both device and system fences per CTA.
    uint4* ring[2] = {nullptr, nullptr};
    uint32_t* dcnt[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        check(cudaMalloc(&ring[r], (size_t)4 * nv4 * 16), "ring");
        check(cudaMemset(ring[r], 0, (size_t)4 * nv4 * 16), "zr");
        check(cudaMalloc(&dcnt[r], 4), "cnt");
        check(cudaMemset(dcnt[r], 0, 4), "zc");
    }
    for (int mode = 0; mode < 2; ++mode) {
        for (int r = 0; r < 2; ++r) check(cudaSetDevice(r), "set");
        for (int i = 0; i < 20; ++i)
            for (int r = 0; r < 2; ++r) {
                const size_t slot = (size_t)(i & 3) * nv4;
                check(cudaSetDevice(r), "set");
                k_peer_multi<<<96, 1024, 0, s[r]>>>((const uint4*)dl[r], ring[r] + slot, ring[r ^ 1] + slot,
                    (uint4*)dout[r], nv4, df[r], df[r ^ 1], dseq[r], dcnt[r], derr[r], mode);
            }
        for (int r = 0; r < 2; ++r) check(cudaStreamSynchronize(s[r]), "warm multi");
        for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
        for (int i = 0; i < iters; ++i)
            for (int r = 0; r < 2; ++r) {
                const size_t slot = (size_t)(i & 3) * nv4;
                check(cudaSetDevice(r), "set");
                k_peer_multi<<<96, 1024, 0, s[r]>>>((const uint4*)dl[r], ring[r] + slot, ring[r ^ 1] + slot,
                    (uint4*)dout[r], nv4, df[r], df[r ^ 1], dseq[r], dcnt[r], derr[r], mode);
            }
        for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            check(cudaStreamSynchronize(s[r]), "sync multi");
            check(cudaEventElapsedTime(&ms[r], e0[r], e1[r]), "elapsed multi");
            check(cudaMemcpy(r == 0 ? out0.data() : out1.data(), dout[r], (size_t)N32 * 4, cudaMemcpyDeviceToHost), "d2h multi");
        }
        int badm = 0;
        for (int i = 0; i < N32; ++i) {
            const uint32_t exp = 101u + 2u * (uint32_t)i;
            if (out0[i] != exp || out1[i] != exp) ++badm;
        }
        std::printf("peer-multi %s: iters=%d gpu0_us=%.2f gpu1_us=%.2f bad=%d\n",
                    mode ? "system_fence" : "device_fence", iters, 1000.0 * ms[0] / iters,
                    1000.0 * ms[1] / iters, badm);
        bad += badm;
    }
    return bad == 0 ? 0 : 1;
}
