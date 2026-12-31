// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"

#include "strata/core/geometry.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/record.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/own_dispatch_mark.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <mutex>
#include <csignal>
#if !defined(_WIN32)   // [claude 12-18] #37: POSIX only (the abort-time maps dump below); MSVC has neither header
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <atomic>
#include <initializer_list>
#include <stdexcept>

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4lat: the prefix draft head's whole-head rounds (exec_full_, n_full_ rows); the other shapes read exec_ / n_dvocab_
#include "strata/core/own_dispatch.hpp"   // [claude] q4aql: the round graphs' own-packet dispatch
#define DF2_EXEC (use_full_ ? exec_full_ : exec_)
#define DF2_HEAD_ROWS (use_full_ && n_full_ > 0 ? n_full_ : n_dvocab_)
namespace strata::kernels {
bool df2_gemm_kv_ring_multi(int L, const Df2Mat* ks, const Df2Mat* vs, const float* const* gks, float* const* krings, float* const* vrings,
                            const void* xq_in, const float* xd_in, int n_in, int ncols, const int32_t* pos, const float* table,
                            int slots, float eps, uint32_t* cnt, void* stream);
bool df2_gemm_swiglu_quant_v2(const Df2Mat& gate, const Df2Mat& up, const void* xq_in, const float* xd_in, int n_in,
                              void* xq, float* xd, void* stream);
bool df2_gemm_conv_rms_quant(const Df2Mat& m, const void* xq_in, const float* xd_in, int n_in, const float* dyn, int dyn_stride,
                             const float* base, float* h, const float* gamma, float* xn, int H, int group, float eps,
                             uint32_t* cnt, float* ss_buf, void* xq_out, float* xd_out, void* stream,
                             void* xq_q81_out = nullptr, bool* did_q81 = nullptr);
bool df2_solo_head_q6k(int head_type, const void* w, const void* x_q81, float* logits, int n_in, int rows, int ncols, void* stream);
}  // namespace strata::kernels
#else
#define DF2_EXEC exec_
#define DF2_HEAD_ROWS n_dvocab_
#endif

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

constexpr int GGML_Q8_0 = 8;

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    prof_report();
    prof_free();
#if __has_include("strata/core/geometry_selected.hpp")
    hs_free();
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a pass still running on another stream
    if (parent_ != nullptr) { auto& v = parent_->clones_; for (size_t k = 0; k < v.size(); ++k) if (v[k] == this) { v.erase(v.begin() + (long) k); break; } }
    for (Dflash2Drafter* cl : clones_) cl->parent_ = nullptr;
    if (ctx_ev_) cudaEventDestroy(ctx_ev_);
#endif
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    delete od_;   // [claude] q4aql (the stream is synchronized)
    od_ = nullptr;
#endif
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
#if __has_include("strata/core/geometry_selected.hpp")
    for (cudaGraphExec_t& e : exec_full_)
        if (e) cudaGraphExecDestroy(e);
#endif
    auto fr = [](void* p) { if (p) cudaFree(p); };
#if __has_include("strata/core/geometry_selected.hpp")
    if (shared_) {   // [claude ms-20261214] a clone (clone_from): its staging, RoPE tables, host buffers, streams and events only
        fr(d_meta_); fr(rt_ctx_); fr(rt_blk_);
        if (wide_) {   // [claude 12-23] set_wide's own buffers (xq_ and logits_ lie in the caller's block), and its place in the batched round
            leave_batch();
            fr(hsel_); fr(topval_); fr(toptok_); fr(topscratch_);
            fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_);
            fr(kblk_); fr(ao_); fr(o_); fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_);
            if (fused_) { fr(xqp2_); fr(xdp2_); fr(fcnt_); }
        }
        if (h_meta_) cudaFreeHost(h_meta_);
        if (h_out_) cudaFreeHost(h_out_);
#if defined(STRATA_USE_HIP)
        cs_ = cs2_ = nullptr;   // [claude 12-23] all clones share one pair: the last owner destroys it
        own_streams_.reset();
#else
        if (cs_) cudaStreamDestroy(cs_);
        if (cs2_) cudaStreamDestroy(cs2_);
#endif
        if (ev_fork_) cudaEventDestroy(ev_fork_);
        if (ev_join_) cudaEventDestroy(ev_join_);
        for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
        return;
    }
    fr(blob_);
    fr(d_meta_);
#else
    fr(blob_); fr(d_meta_);
#endif
    fr(xq_); fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rt_blk_);
    for (int l = 0; l < 8; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(ao_); fr(o_);
    fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
    fr(dvocab_); fr(dhead_);
#if __has_include("strata/core/geometry_selected.hpp")
    fr(xqp2_); fr(xdp2_); fr(fcnt_);
#endif
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
}

// STRATA_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    delete prof_;
    prof_ = nullptr;
}

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("STRATA_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    cudaStreamSynchronize(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
#if __has_include("strata/core/geometry_selected.hpp")
    if (prof_->rounds % 200 == 0) prof_report();   // [claude] q4tp2: a serve stopped by a signal never reaches the report at exit
#endif
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "strata dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    // [claude] df2q4: exactly two drafter shapes - Flash-Next's (32 heads / 8 K/V, hidden 2560) and Qwen4-35B-A3B's (16 heads / 2 K/V, hidden 2048)
    const bool flash_next_shape = NH_ == 32 && NKV_ == 8 && HD_ == 128 && rank_ == 256 && N_ == 2560;
    const bool qwen4_shape = NH_ == 16 && NKV_ == 2 && HD_ == 128 && rank_ == 256 && N_ == 2048;
    if (tensors_.empty() || !(flash_next_shape || qwen4_shape) || L_ > 8 || window_ + 16 > kRing) {
        err = "dflash2: the pack's shape is not the Flash-Next drafter this engine was written for";
        return false;
    }
    // the taps are the target's residual width and the drafter embeds with the target's token embedding: its hidden is the compiled n_embd
    if ((int64_t) N_ != kCompiledGeometry.n_embd) {
        err = "dflash2: the pack's hidden size " + std::to_string(N_) + " is not this build's model width " + std::to_string((long long) kCompiledGeometry.n_embd) +
              " (built for " + kGeometryName + ")";
        return false;
    }
    if (!kernels::df2_attention_supported(NKV_, NH_ / NKV_)) {
        err = "dflash2: this build has no attention kernel for " + std::to_string(NKV_) + " K/V heads x " + std::to_string(NH_ / NKV_) + " query heads";
        return false;
    }
    // the activation staging holds 5 taps of N_ (alloc); the dynamic conv kernels are 4 * N_ / group_ a row ([prepare, finish] x 2 taps)
    dyn_stride_ = N_ % group_ == 0 ? 4 * N_ / group_ : 0;
    {
        const Tensor* akp = nullptr;
        for (const Tensor& t : tensors_)
            if (t.name == "layers.0.attention_conv.kernel_projection.weight") akp = &t;
        if (taps_.empty() || taps_.size() > 5 || dyn_stride_ == 0 || dyn_stride_ % 16 != 0 || akp == nullptr || akp->rows != dyn_stride_ ||
            I_ % 512 != 0 || I_ > 5 * N_) {
            err = "dflash2: the pack's taps / conv groups / intermediate size are not ones this drafter was written for";
            return false;
        }
    }
    round_window_ = window_;
    ring_pos_.assign((size_t) kRing, -1);
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA and HIP gfx1100 by default; STRATA_DF2_PRIO=0/1 overrides, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP)
    const bool hi_prio = [&] {
        if (const char* e = std::getenv("STRATA_DF2_PRIO"); e && e[0]) return e[0] != '0';
        hipDeviceProp_t prop{};
        return hipGetDeviceProperties(&prop, device_) == hipSuccess && std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0;
    }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return !(e && e[0] == '0'); }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2: stream";
        return false;
    }
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < 8; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: events"; return false; }
    if (const char* e = std::getenv("STRATA_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("STRATA_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        cudaEventCreate(&ev_a_);
        cudaEventCreate(&ev_b_);
    }
    return alloc(err);
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    const size_t kv_stride = B * (size_t) NKV_ * (size_t) HD_;
    bool ok = dev(&d_meta_, 32) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xqp_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdp_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&xqc_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdc_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&rt_ctx_, B * 128) && dev(&rt_blk_, B * 128) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, (size_t) L_ * kv_stride) && dev(&vc_, (size_t) L_ * kv_stride) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&xc_, B * N_) && dev(&dyn_, B * (size_t) dyn_stride_) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, (size_t) kernels::kDf2MaxChunks * (size_t) std::max(NH_ * kRows, 8 * 32) * 130) && dev(&fn_, B * N_) && dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    for (int l = 0; ok && l < L_; ++l) ok = dev(&kring_[l], (size_t) kRing * NKV_ * HD_) && dev(&vring_[l], (size_t) kRing * NKV_ * HD_);
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4dfuse: the fused launches (default on; STRATA_DF2_FUSE=0 off) need a second planar buffer and their counters
    {
        const char* fe = std::getenv("STRATA_DF2_FUSE");
        // bits: 1 akp/mkp + conv, 2 q/k/v + norm/rope, 4 gate/up + swiglu, 8 context k/v + ring.  Default 11: 1 XTX harness (300 rounds) 0.954 ->
        // 0.924 ms a round; 4 alone costs +0.009 (the 3072 blocks' count + fence outweigh the swiglu launch), so it is off
        fmask_ = fe && fe[0] ? std::atoi(fe) : 11;
        fused_ = fmask_ != 0 && kernels::df2_fused_supported(N_, N_, group_, I_) && (NH_ * HD_) % 512 == 0 && I_ % 512 == 0;
        if (ok && fused_) {
            ok = dev(&xqp2_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdp2_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&fcnt_, 512);
            if (ok) { cudaMemset(xqp2_, 0, (size_t) 5 * N_ * 8 + 4096); cudaMemset(xdp2_, 0, ((size_t) 5 * N_ / 32 * 8 + 64) * 4); cudaMemset(fcnt_, 0, 512 * 4); }
        }
    }
#endif
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    cudaMemset(rt_ctx_, 0, B * 128 * 4);
    cudaMemset(xqp_, 0, (size_t) 5 * N_ * 8 + 4096);
    cudaMemset(xdp_, 0, ((size_t) 5 * N_ / 32 * 8 + 64) * 4);
    cudaMemset(xqc_, 0, (size_t) 5 * N_ * 8 + 4096);
    cudaMemset(xdc_, 0, ((size_t) 5 * N_ / 32 * 8 + 64) * 4);
    for (int l = 0; l < L_; ++l) { cudaMemset(kring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); cudaMemset(vring_[l], 0, (size_t) kRing * NKV_ * HD_ * 4); }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
        vram_ += vocab.size() * 4;
        cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    const bool had_logits = logits_ != nullptr;
    if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
    if (!had_logits) vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;   // (bind() counted the ones it made for the whole head)
    bound_ = true;
    return true;
}

bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    if (!vocab_file.empty()) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    // [claude] df2q4: a vocabulary file that lists every head row in order is the whole head: read it in place (no gathered copy)
    if (!vocab.empty() && (int64_t) vocab.size() == head_rows) {
        bool identity = true;
        for (size_t i = 0; identity && i < vocab.size(); ++i) identity = vocab[i] == (int32_t) i;
        if (identity) vocab.clear();
    }
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4lat: a vocabulary file that lists the head's first M rows in order is a prefix of the head: read in place
    // too (M rows, no gathered copy - the copy's VRAM pushed resident experts out).  The drafter only proposes; the
    // verify's output is unchanged.
    const int64_t whole_rows = head_rows;
    if (!vocab.empty() && (int64_t) vocab.size() < head_rows) {
        bool prefix = true;
        for (size_t i = 0; prefix && i < vocab.size(); ++i) prefix = vocab[i] == (int32_t) i;
        if (prefix) { head_rows = (int64_t) vocab.size(); vocab.clear(); }
    }
    // The whole head (an identity vocabulary file, or none) drafts from its first kDf2HeadRows rows by default - the draft head's
    // read was 0.71 ms of a 2.5 ms round - and a round reads the whole head while a text token at or past them (not a control token)
    // is in the session's last kHighWindow positions (draft()).  Serve, 1 XTX: 46-prompt QA set 209.9 -> 221.6 tok/s, a Chinese set
    // 176.8 -> 179.6, a 10-language set 157.9 -> 158.3 (every prompt within +-1); replies identical (the drafter only proposes).
    // A fixed 131K / 200K prefix lost 11% / 4% on Spanish.  STRATA_DF2_HEAD_ROWS=M sets the prefix, 0 = the whole head always.
    int64_t full_rows = 0;
    if (vocab.empty() && head_rows == whole_rows) {
        // [claude 12-19] 200K -> 131,072: draft 1.60 -> 1.40 ms/round on English/code (AMD-Engine prompts), Chinese 1.60 -> 1.56,
        // 10 languages flat, replies identical (98,304 was 1.30 but Chinese 1.71: its whole-head rounds came more often)
        constexpr int64_t kDf2HeadRows = 131072;
        const char* hr = std::getenv("STRATA_DF2_HEAD_ROWS");
        const int64_t m = hr != nullptr ? std::atoll(hr) : kDf2HeadRows;
        if (m > 0 && m < head_rows) { full_rows = head_rows; head_rows = m; }
    }
    // [claude 12-19] STRATA_DF2_RING=R (with a vocabulary file): the file's tokens + every control token stay; R more slots take the
    // tokens the session sees (ring_note), so a reply's own rare words (names, identifiers, another language) can be drafted.
    // The slots start with tokens outside the static set (distinct: a token is in the head at most once).
    int64_t ring_cap = 0, ring_static = 0;
    const void* const full_hw = hw;
    if (!vocab.empty()) {
        const char* rv = std::getenv("STRATA_DF2_RING");
        ring_cap = rv != nullptr ? std::max<int64_t>(0, std::atoll(rv)) : 0;
        if (ring_cap > 0) {
            std::vector<char> in((size_t) head_rows, 0);
            std::vector<int32_t> v2;
            v2.reserve(vocab.size() + 512 + (size_t) ring_cap);
            for (int32_t t : vocab) if (t >= 0 && t < head_rows && !in[(size_t) t]) { in[(size_t) t] = 1; v2.push_back(t); }
            for (int64_t t = kSpecialFrom; t < head_rows; ++t) if (!in[(size_t) t]) { in[(size_t) t] = 1; v2.push_back((int32_t) t); }
            ring_static = (int64_t) v2.size();
            ring_cap = std::min<int64_t>(ring_cap, head_rows - ring_static);
            for (int64_t t = 0, k = 0; t < head_rows && k < ring_cap; ++t) if (!in[(size_t) t]) { in[(size_t) t] = 1; v2.push_back((int32_t) t); ++k; }
            vocab.swap(v2);
        }
    }
#endif
    if (!vocab.empty()) {
        int32_t* dv = nullptr;
        if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &dhead_, (size_t) ((int64_t) vocab.size() * row_bytes)) != cudaSuccess) {
            if (dv) cudaFree(dv);
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        cudaDeviceSynchronize();
        cudaFree(dv);
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
#if __has_include("strata/core/geometry_selected.hpp")
    if (full_rows > 0) {   // the whole-head rounds write the whole head's logits: the buffer holds them (bind_raw sizes it otherwise)
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) full_rows * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) full_rows * 4;
        n_full_ = full_rows;
    }
#endif
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
#if __has_include("strata/core/geometry_selected.hpp")
    if (ring_cap > 0) {
        auto r = std::make_shared<Ring>();
        r->n_static = ring_static; r->cap = ring_cap; r->full = full_hw; r->row_bytes = row_bytes;
        r->slot_of.assign((size_t) whole_rows, -1);
        r->slot_tok.assign(vocab.begin(), vocab.end());
        for (size_t i = 0; i < vocab.size(); ++i) r->slot_of[(size_t) vocab[i]] = (int32_t) i;
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, (size_t) ring_cap * 2 * 4, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &r->d_pairs, hp, 0) != cudaSuccess || cudaEventCreateWithFlags(&r->done, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: the draft head ring's staging";
            return false;
        }
        r->h_pairs = (int32_t*) hp;
        ring_ = r;
        std::fprintf(stderr, "strata dflash2: draft head ring: %lld static tokens + %lld ring slots (STRATA_DF2_RING)\n",
                     (long long) ring_static, (long long) ring_cap);
    }
#endif
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB), drafter %.0f MiB of VRAM\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / 1048576.0, (double) vram_ / 1048576.0);
    return true;
}

void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs);
}

#if __has_include("strata/core/geometry_selected.hpp")
kernels::Df2Mat Dflash2Drafter::mat(const std::string& name, float* out) const {
    const Tensor& t = find(name);
    return kernels::Df2Mat{blob_ + t.off, out, (int) t.rows};
}
#endif

#if defined(STRATA_USE_HIP) && __has_include("strata/core/geometry_selected.hpp")
// [claude 12-18] the batch drafter's streams (slot clones, head split): the device's highest priority by default - C4 12.34 -> 12.28
// ms/window (3 pairs, replies 8/8; the round no longer queues behind the async batch commit).  STRATA_DF2_PRIO=0: default priority
static int df2_prio_hi() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DF2_PRIO");
        int lo = 0, hi = 0;
        if ((e && e[0] == '0') || hipDeviceGetStreamPriorityRange(&lo, &hi) != hipSuccess) return 0;
        return hi;
    }();
    return v;
}
#endif
bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    try {
        const int tap_n = (int) taps_.size() * N_;
        df2_rope_table(d_meta_ + 0, n, theta_, rt_ctx_, cs);
        stamp("df2_rope_table");
        own_dispatch_mark(cs);   // disjoint from rt_ctx_; both drain at gemm:fc
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_);
        stamp("gemm:fc");
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        stamp("df2_rms_quant");
#if __has_include("strata/core/geometry_selected.hpp")
        const size_t kv_stride = (size_t) kRows * (size_t) NKV_ * (size_t) HD_;
        if (fused_ && (fmask_ & 8) && !fork_ && L_ <= 8) {
            Df2Mat ks[8], vs[8];
            const float* gks[8];
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                ks[l] = mat(p + "self_attn.k_proj.weight", kc_ + (size_t) l * kv_stride);
                vs[l] = mat(p + "self_attn.v_proj.weight", vc_ + (size_t) l * kv_stride);
                gks[l] = f32(p + "self_attn.k_norm.weight");
            }
            if (df2_gemm_kv_ring_multi(L_, ks, vs, gks, kring_, vring_, xqc_, xdc_, N_, n, d_meta_ + 0, rt_ctx_, kRing, eps_, fcnt_ + 256, cs)) {
                stamp("gemm_kv_ring_multi");
                return true;
            }
        }
#endif
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
#if __has_include("strata/core/geometry_selected.hpp")
            if (fused_ && (fmask_ & 8)) {   // [claude] q4dfuse: k / v and the ring write in one launch
                if (l > 0 && !fork_) own_dispatch_mark(cs);
                df2_gemm_kv_ring(mat(kp, kc_ + (size_t) l * kv_stride), mat(vp, vc_ + (size_t) l * kv_stride), xqc_, xdc_, N_, n,
                                 f32(p + "self_attn.k_norm.weight"), d_meta_ + 0, rt_ctx_, kring_[l], vring_[l], kRing, eps_, fcnt_ + 256 + l * 16, cs);
                stamp("gemm_kv_ring");
                if (fork_) cudaEventRecord(ev_ctx_[l], cs);
                continue;
            }
#endif
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xqc_, xdc_);
            stamp("gemm:kp");
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), d_meta_ + 0, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs);
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
static int df2_dbg_layers(int L) { static const int v = [] { const char* e = std::getenv("STRATA_DF2_CHECK_LAYERS"); return e ? std::atoi(e) : 0; }(); return v > 0 && v < L ? v : L; }
#define DF2_LAYERS(L) df2_dbg_layers(L)   // [claude 12-15] debug: STRATA_DF2_CHECK_LAYERS
#else
#define DF2_LAYERS(L) (L)
#endif
bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err) {
    using namespace kernels;
    try {
        const int B = kRows;
        if (!fork_ && !skip_part("ctx")) own_dispatch_mark(cs);   // disjoint from kv_ring (d_meta_ drained at record_context)
        df2_rope_table(d_meta_ + 8, B, theta_, rt_blk_, cs);
        stamp("df2_rope_table");
        own_dispatch_mark(cs);   // disjoint from rt_blk_ (and kv_ring); all drain at df2_rms_quant
        embed_(d_meta_ + 24, B, h_, cs);
        stamp("embed_");
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        stamp("df2_rms_quant");
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude] q4dfuse: 9 launches a layer instead of 14 (GEMM + its elementwise step fused, bitwise the same); the planar activations
        // alternate between xqp_ (A) and xqp2_ (B) so a fused launch never writes what its GEMM still reads
        bool fused_q81 = false;
        for (int l = 0; fused_ && l < DF2_LAYERS(L_); ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            if (fmask_ & 1) df2_gemm_conv_quant(mat(akp, dyn_), xqp_, xdp_, N_, xn_, base_a, N_, group_, xqp2_, xdp2_, cs);   // A -> B
            else { gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_); df2_conv_quant(xn_, dyn_, dyn_stride_, base_a, B, N_, group_, xqp2_, xdp2_, cs); }
            stamp("gemm_conv_quant");
            if (fmask_ & 2) df2_gemm_qkv_norm_rope(mat(qp, q_), mat(kp, k_), mat(vp, v_), xqp2_, xdp2_, N_, f32(p + "self_attn.q_norm.weight"),
                                                   f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, eps_, fcnt_, cs);
            else {
                gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp2_, xdp2_);
                df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            }
            stamp("gemm_qkv_norm_rope");
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);
            df2_attention_gqa(NKV_, NH_ / NKV_, qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, round_window_, part_, xqp_, xdp_, cs);   // -> A
            stamp("df2_attention");
            if (!df2_gemm_conv_rms_quant(mat(p + "self_attn.o_proj.weight", o_), xqp_, xdp_, N_, dyn_ + dyn_stride_ / 2, dyn_stride_, base_a + 2 * N_, h_,
                                         f32(p + "post_attention_layernorm.weight"), xn_, N_, group_, eps_, fcnt_ + 456, reinterpret_cast<float*>(fcnt_ + 448),
                                         xqp_, xdp_, cs)) {
                gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
                stamp("gemm:o_proj");
                df2_conv_rms_quant(o_, dyn_ + dyn_stride_ / 2, dyn_stride_, base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_,
                                   xdp_, cs);   // -> A
            }
            stamp("df2_conv_rms_quant");
            if (fmask_ & 1) df2_gemm_conv_quant(mat(mkp, dyn_), xqp_, xdp_, N_, xn_, base_m, N_, group_, xqp2_, xdp2_, cs);   // A -> B
            else { gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_); df2_conv_quant(xn_, dyn_, dyn_stride_, base_m, B, N_, group_, xqp2_, xdp2_, cs); }
            stamp("gemm_conv_quant");
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            if (!df2_gemm_swiglu_quant_v2(mat(gp, gate_), mat(up, up_), xqp2_, xdp2_, N_, xqp_, xdp_, cs)) {
                if (fmask_ & 4) df2_gemm_swiglu_quant(mat(gp, gate_), mat(up, up_), xqp2_, xdp2_, N_, fcnt_, xqp_, xdp_, cs);   // B -> A
                else { gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp2_, xdp2_); df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs); }
            }
            stamp("gemm_swiglu_quant");
            const bool last_l = (l + 1 == DF2_LAYERS(L_));
            const std::string next_gamma = !last_l ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            bool did_q81 = false;
            if (!df2_gemm_conv_rms_quant(mat(p + "mlp.down_proj.weight", mlp_), xqp_, xdp_, I_, dyn_ + dyn_stride_ / 2, dyn_stride_, base_m + 2 * N_, h_,
                                         f32(next_gamma), !last_l ? xn_ : fn_, N_, group_, eps_, fcnt_ + 456, reinterpret_cast<float*>(fcnt_ + 448),
                                         xqp_, xdp_, cs, last_l ? static_cast<void*>(xq_) : nullptr, &did_q81)) {
                gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
                stamp("gemm:mlp.down_proj");
                df2_conv_rms_quant(mlp_, dyn_ + dyn_stride_ / 2, dyn_stride_, base_m + 2 * N_, h_, f32(next_gamma), !last_l ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_,
                                   cs);   // -> A
            } else if (last_l && did_q81) {
                fused_q81 = true;
            }
            stamp("df2_conv_rms_quant");
        }
        for (int l = 0; !fused_ && l < DF2_LAYERS(L_); ++l) {
#else
        const bool fused_q81 = false;
        for (int l = 0; l < L_; ++l) {
#endif
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            if (!skip_part("tiny")) gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:akp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, dyn_stride_, base_a, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("qkvo")) gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            stamp("gemm:qp");
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            stamp("df2_norm_rope_qk");
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            if (!skip_part("attn")) df2_attention_gqa(NKV_, NH_ / NKV_, qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, round_window_, part_, xqp_, xdp_, cs);
            stamp("df2_attention");
            if (!skip_part("qkvo")) gemm({(p + "self_attn.o_proj.weight").c_str()}, {o_}, B, cs, xqp_, xdp_);
            stamp("gemm:o_proj");
            if (!skip_part("small")) df2_conv_rms_quant(o_, dyn_ + dyn_stride_ / 2, dyn_stride_, base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
            if (!skip_part("tiny")) gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:mkp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, dyn_stride_, base_m, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("mlp")) gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            stamp("gemm:gp");
            if (!skip_part("small")) df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            stamp("df2_swiglu_quant");
            if (!skip_part("mlp")) gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            stamp("gemm:mlp.down_proj");
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < DF2_LAYERS(L_) ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            if (!skip_part("small")) df2_conv_rms_quant(mlp_, dyn_ + dyn_stride_ / 2, dyn_stride_, base_m + 2 * N_, h_, f32(next_gamma), l + 1 < DF2_LAYERS(L_) ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
        }
        if (!fused_q81) native_quantize_q8_1(fn_ + N_, xq_, N_, kDrafts, cs);   // rows 1..7, the head's format
        // Last layer's conv_rms_quant / gemm_wide_crq already wrote bit-exact planar Q8 of fn_[0..7] into xqp_/xdp_,
        // so rows 1..7 already live at xqp_ + N_ / xdp_ + N_ / 32 (both 64B+ aligned); skip redundant quant_rows launch.
#if __has_include("strata/core/geometry_selected.hpp")
        const bool reuse_fn_q = DF2_LAYERS(L_) > 0 && (fused_ || !skip_part("small"));
#else
        const bool reuse_fn_q = false;   // [maintainers] the Flash-Next build has no fused_ and keeps its own launches
#endif
        const uint8_t* sel_xq = reuse_fn_q ? (xqp_ + N_) : xqp_;
        const float* sel_xd = reuse_fn_q ? (xdp_ + N_ / 32) : xdp_;
        if (!reuse_fn_q) df2_quant_rows(fn_ + N_, N_, kDrafts, xqp_, xdp_, cs);   // and the selector projection's
#if __has_include("strata/core/geometry_selected.hpp")
        if (wide_ && !use_full_) {   // [claude 12-15] the wide head: the head, top-k and selector run after every slot's round (draft_many)
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, kDrafts, cs, sel_xq, sel_xd);
            return true;
        }
#endif
#if __has_include("strata/core/geometry_selected.hpp")
        if (hs_on_) {   // [claude] q4tp2: the head split (set_head_peer): the q8_1 rows to the other card, rows [0, row0) of the round's
                        // head (the prefix or the whole head) here, its partials merged
            const int f = hs_set();
            volatile uint32_t* hf = (volatile uint32_t*) hs_hd1_;
            handoff_publish((float*) (hs_hd1_ + 64), (const float*) xq_, (int64_t) (hs_xq_bytes_ / 4), nullptr, 0, nullptr, 0, hs_cnt1_,
                            (uint32_t*) &hf[0], cs);
            if (!skip_part("head")) native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) hs_row0_[f], kDrafts, cs);
            stamp("native_mmvq");
            df2_topk_part_range(logits_, hs_row0_[f], (int) DF2_HEAD_ROWS, 0, hs_split_[f], kDrafts, topscratch_, cs);
            wait_handoff((const uint32_t*) &hf[1], 1u, (uint32_t*) &hf[2], 100000000ull, cs);
            df2_topk_merge2(topscratch_, (const uint32_t*) (hs_hd1_ + 64 + hs_xq_bytes_), hs_split_[f], dvocab_, kDrafts, topval_, toptok_, cs);
            stamp("df2_topk");
        } else
#endif
        {
        if (!skip_part("head")) {
#if __has_include("strata/core/geometry_selected.hpp")
            if (!df2_solo_head_q6k(head_type_, head_w_, xq_, logits_, N_, (int) DF2_HEAD_ROWS, kDrafts, cs))
#endif
                native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) DF2_HEAD_ROWS, kDrafts, cs);
        }
        stamp("native_mmvq");
        df2_topk(logits_, (int) DF2_HEAD_ROWS, dvocab_, kDrafts, topscratch_, topval_, toptok_, cs);
        stamp("df2_topk");
        }
        own_dispatch_mark(cs);   // runs beside 7-block topk_merge (sel_xq/sel_xd ready since last layer); both drain at df2_select
        gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, kDrafts, cs, sel_xq, sel_xd);
        stamp("gemm:candidate_selector.hidden_projection");
        df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off),
                   reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off), rank_, kDrafts, d_meta_ + 16, out_tok_,
                   out_prob_, cs);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    if (DF2_EXEC[n]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
    bool ok = recorded("dflash2", err, [&] { kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_); return true; });
    // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
    // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (STRATA_DF2_FORK=1 / 0 overrides)
#if defined(STRATA_USE_HIP)
    static const bool fork_default = false;
#else
    static const bool fork_default = true;
#endif
    static const bool fork_on = [] { const char* e = std::getenv("STRATA_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
    fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    static const bool od_marks_on = [] {
        const char* v = std::getenv("STRATA_DF2_OD_MARKS"), *w = std::getenv("STRATA_OD_BESIDE");
        return !(v && v[0] == '0') && !(w && w[0] == '0');
    }();
    struct MarksGuard { ~MarksGuard() { strata::kernels::own_dispatch_marks(false); } } marks_guard;
    strata::kernels::own_dispatch_marks(od_marks_on && own_dispatch_enabled() && !shared_ && prof_ == nullptr && !fork_);
#endif
    if (fork_) {
        cudaEventRecord(ev_fork_, cs_);
        cudaStreamWaitEvent(cs2_, ev_fork_, 0);
    }
    if (ok) ok = record_context(taps, n, fork_ ? cs2_ : cs_, err);
    if (fork_) cudaEventRecord(ev_join_, cs2_);
    if (ok) ok = record_block(cs_, err);
    if (fork_) cudaStreamWaitEvent(cs_, ev_join_, 0);
    fork_ = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(&DF2_EXEC[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    if (own_dispatch_enabled()) {   // [claude] q4aql: the round graph's node count, and no tape left at this address
        size_t nodes = 0;
        if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) { nodes = 0; (void) cudaGetLastError(); }
        if (od_ == nullptr) od_ = new OwnDispatch(device_, cs_);
        od_->note(DF2_EXEC[n], nodes);
    }
#endif
    cudaGraphDestroy(graph);
    cudaGraphUpload(DF2_EXEC[n], cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;
    for (int n = 1; n <= kRows; ++n)
        if (!capture(n, taps, err)) return false;
#if __has_include("strata/core/geometry_selected.hpp")
    if (n_full_ > 0) {
        use_full_ = true;
        for (int n = 1; n <= kRows; ++n)
            if (!capture(n, taps, err)) { use_full_ = false; return false; }
        use_full_ = false;
    }
#endif
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-19] 1-GPU slot-drafter corruption hunt: a slot drafter's ring / wide area lives in the expert cache's first slots, which
// hold experts again while the batch slots are released (generate's ms_release).  STRATA_DF2_SLOT_GUARD=1 (bench): every GPU write
// of a slot drafter checks that the slots are the batch's (Dflash2Drafter::set_slots_owned) and says so once per call site if not.
std::atomic<int> g_df2_slots_owned{1};
static bool df2_slot_guard_on() { static const bool on = [] { const char* v = std::getenv("STRATA_DF2_SLOT_GUARD"); return v && v[0] == '1'; }(); return on; }
static void df2_slot_guard(bool slot_drafter, const char* where) {
    if (!slot_drafter || !df2_slot_guard_on() || g_df2_slots_owned.load()) return;
    static std::atomic<int> said{0};
    if (said.fetch_add(1) < 32) std::fprintf(stderr, "strata DF2 SLOT GUARD: a slot drafter wrote its ring area while the batch slots hold experts (%s)\n", where);
}
void Dflash2Drafter::set_slots_owned(bool owned) { g_df2_slots_owned.store(owned ? 1 : 0); }
#define DF2_SLOT_GUARD(where) df2_slot_guard(shared_, where)
#else
#define DF2_SLOT_GUARD(where) ((void) 0)
#endif
bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    DF2_SLOT_GUARD("context");
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, cudaStream_t s, std::string& err) {
    DF2_SLOT_GUARD("context_async");
    if (n < 1 || n > kRows) { err = "dflash2: context_async takes 1..kRows rows"; return false; }
    ctx_wait();
    const OnDevice on_device(device_);
    if (ctx_ev_ == nullptr && cudaEventCreateWithFlags(&ctx_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: context event"; return false;
    }
    const int m = (int) n;
    for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, s);
    if (!record_context(taps, m, s, err)) return false;
    if (cudaEventRecord(ctx_ev_, s) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    return true;
}
#endif

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    DF2_SLOT_GUARD("draft");
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
#if __has_include("strata/core/geometry_selected.hpp")
    // a token at or past the prefix (the anchor, or one of the session's last kHighWindow) - text that uses the head's later rows:
    // this round reads the whole head
    if (n_full_ > 0 && high(anchor)) last_high_ = pos0 + n_new;
    use_full_ = n_full_ > 0 && last_high_ >= 0 && last_high_ + kHighWindow > pos0 + n_new;
    if (use_full_) ++full_rounds;
#endif
    if (!prof_ && !DF2_EXEC[n_new]) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) h_meta_[i] = (int32_t) (pos0 + i);
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    const int64_t s = pos0 + n_new;
    if (check_ring_) {   // [claude] df2q4: a request's first round: a row of its window that no prompt path wrote raises the floor above it
        check_ring_ = false;
        if (ring_pos_.size() == (size_t) kRing) {
            const int64_t lo = std::max<int64_t>(floor_, std::max<int64_t>(0, s - (int64_t) window_ + 1));
            for (int64_t p = pos0 - 1; p >= lo; --p)
                if (ring_pos_[(size_t) (p % kRing)] != p) { floor_ = p + 1; ++missing_floors; break; }
        }
    }
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4tp2: the head split's flags down before either card's part of the round starts (both finished the last round)
    if (hs_on_) for (int i = 0; i < 4; ++i) ((volatile uint32_t*) hs_host_)[i] = 0u;
    auto hs_launch = [&]() -> bool {
        if (!hs_on_) return true;
        const OnDevice on_peer(hs_dev_);
        if (cudaGraphLaunch(hs_exec_[hs_set()], hs_cs_) == cudaSuccess) return true;
        err = std::string("dflash2 draft (the other card's half of the head): ") + cudaGetErrorString(cudaGetLastError());
        return false;
    };
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    if (ring_ && !ring_flush(cs_)) { err = "dflash2: the draft head ring's rows"; return false; }
#endif
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    // [claude] df2q4 serve: the ring's rows of this session start at floor_ (begin_request), above where the window would start: the
    // round runs without its graph with a window that starts at floor_ (a graph holds window_), so no row of another session is read
    const bool eager = floor_ > 0 && floor_ > s - (int64_t) window_ + 1 && !prof_;
#if __has_include("strata/core/geometry_selected.hpp")
    if ((eager || prof_) && !hs_launch()) return false;   // (these wait on the stream as they go: the other card's part goes first)
#endif
    if (eager) {
        ++eager_rounds;
        round_window_ = (int) std::max<int64_t>(1, s - floor_ + 1);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        const bool ok = record_context(taps, n_new, cs_, err) && record_block(cs_, err);
        round_window_ = window_;
        if (!ok) return false;
    } else
    if (prof_) {   // the same round without its graph, an event after every stage
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        stamp("start");
        if (!record_context(taps, n_new, cs_, err) || !record_block(cs_, err)) return false;
        prof_collect();
    } else
    {
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    // [claude] q4aql: the round graph as own packets (own_dispatch.hpp); it waits on no host flag
    cudaError_t oe = cudaSuccess;
    if (od_ != nullptr && od_->launch(DF2_EXEC[n_new], 0, oe, [this](cudaGraphExec_t x) {
            for (int i = 0; i <= kRows; ++i) if (exec_[i] == x || exec_full_[i] == x) return true;
            return false; })) {
        if (oe != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(oe); return false; }
    } else
#endif
    if (cudaGraphLaunch(DF2_EXEC[n_new], cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
#if __has_include("strata/core/geometry_selected.hpp")
    if (!hs_launch()) return false;
#endif
    }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    (void) cudaStreamQuery(cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
#if __has_include("strata/core/geometry_selected.hpp")
    if (hs_on_) {
        {
            const OnDevice on_peer(hs_dev_);
            if (cudaStreamSynchronize(hs_cs_) != cudaSuccess) { err = std::string("dflash2 draft (the other card): ") + cudaGetErrorString(cudaGetLastError()); return false; }
        }
        const volatile uint32_t* hf = (const volatile uint32_t*) hs_host_;
        // [claude 12-18] STRATA_DF2_HS_FAIL_AT=N (test only): round N takes the timeout's fallback, as if a card had waited
        static const long hs_fail_at = [] { const char* e = std::getenv("STRATA_DF2_HS_FAIL_AT"); return e ? std::atol(e) : -1L; }();
        static long hs_rounds = 0;
        const bool hs_forced = hs_fail_at >= 0 && hs_rounds++ == hs_fail_at;
        // [claude 12-18] a timed-out round (a card waited 100 ms for the other) only drops its drafts: both cards' streams are synchronized
        // above, so nothing of the round is in flight and the next round resets the flags.  Turning the split off mid-run (rebuilding the
        // round's graphs for one card) faulted the GPU in a --batch engine (Q8 4 clients, 7 of 8 loads with the timeout forced), so
        // that is kept for a split that times out 3 rounds in a row.  Drafts are proposals: the tokens are the verifier's either way.
        static int hs_timeouts = 0;
        const bool hs_late = hf[2] != 0u || hf[3] != 0u || hs_forced;
        hs_timeouts = hs_late ? hs_timeouts + 1 : 0;
        if (hs_late && hs_timeouts < 3) {
            std::fprintf(stderr, "strata dflash2: the draft head split timed out (CUDA%d waited %u, CUDA%d %u); this round's drafts are dropped (%d in a row)\n",
                         device_, hf[2], hs_dev_, hf[3], hs_timeouts);
            for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; ((volatile float*) h_out_)[16 + i] = 0.0f; }
        } else if (hs_late) {
            std::fprintf(stderr, "strata dflash2: the draft head split timed out (CUDA%d waited %u, CUDA%d %u); the head runs on CUDA%d alone from now on\n",
                         device_, hf[2], hs_dev_, hf[3], device_);
            hs_free();
            for (cudaGraphExec_t& e : exec_)
                if (e) { cudaGraphExecDestroy(e); e = nullptr; }
            for (cudaGraphExec_t& e : exec_full_)
                if (e) { cudaGraphExecDestroy(e); e = nullptr; }
            for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; ((volatile float*) h_out_)[16 + i] = 0.0f; }
        }
    }
#endif
    for (int i = 0; i < kDrafts; ++i) {
        drafts[i] = ((volatile int32_t*) h_out_)[i];
        if (probs) probs[i] = ((volatile float*) h_out_)[16 + i];
    }
#if __has_include("strata/core/geometry_selected.hpp")
    {   // [claude] q4tp2 diagnostics STRATA_DF2_DRAFT_LOG=file: every round's position, anchor, drafts and their probabilities (bits)
        static FILE* dl = [] { const char* v = std::getenv("STRATA_DF2_DRAFT_LOG"); return v != nullptr ? std::fopen(v, "w") : nullptr; }();
        if (dl != nullptr) {
            std::fprintf(dl, "%lld %d %d %c", (long long) pos0, n_new, anchor, use_full_ ? 'F' : 'P');
            for (int i = 0; i < kDrafts; ++i) {
                const float pv = ((volatile float*) h_out_)[16 + i];
                uint32_t u;
                std::memcpy(&u, &pv, 4);
                std::fprintf(dl, " %d:%08x", ((volatile int32_t*) h_out_)[i], u);
            }
            {   // [claude 12-17] the 16 candidates of every draft position (Codex c4800 coverage oracle): " | id id ... (7 x 16)"
                int32_t tk[kDrafts * 16];
                if (cudaMemcpy(tk, toptok_, sizeof tk, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    std::fputs(" |", dl);
                    for (int i = 0; i < kDrafts * 16; ++i) std::fprintf(dl, " %d", tk[i]);
                } else (void) cudaGetLastError();
            }
            std::fputc(10, dl);
            std::fflush(dl);
        }
    }
#endif
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
void Dflash2Drafter::ring_note(const int32_t* tok, int64_t n) {
    Ring& r = *ring_;
    std::lock_guard<std::mutex> lk(r.mu);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t t = tok[i];
        if (t < 0 || (size_t) t >= r.slot_of.size() || r.slot_of[(size_t) t] >= 0) continue;
        const int64_t slot = r.n_static + (r.next++ % r.cap);
        const int32_t old = r.slot_tok[(size_t) slot];
        if (old >= 0) r.slot_of[(size_t) old] = -1;
        r.slot_of[(size_t) t] = (int32_t) slot;
        r.slot_tok[(size_t) slot] = t;
        r.pend.push_back((int32_t) slot);
        r.pend.push_back(t);
    }
}
bool Dflash2Drafter::ring_flush(cudaStream_t s) {
    Ring& r = *ring_;
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.pend.empty()) return true;
    if (cudaEventSynchronize(r.done) != cudaSuccess) return false;   // the last scatter read its pairs
    // each slot's latest token only (a slot taken twice since the last flush)
    std::vector<char> seen((size_t) r.cap, 0);
    int n = 0;
    for (size_t i = r.pend.size(); i >= 2; i -= 2) {
        const int32_t slot = r.pend[i - 2], t = r.pend[i - 1];
        const size_t k = (size_t) (slot - r.n_static);
        if (seen[k] || r.slot_tok[(size_t) slot] != t) continue;
        seen[k] = 1;
        r.h_pairs[2 * n] = slot; r.h_pairs[2 * n + 1] = t; ++n;
    }
    r.pend.clear();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::df2_ring_scatter(r.full, r.row_bytes, r.d_pairs, n, dhead_, dvocab_, s);
    r.moved += n;
    // the round's graph may go out as own packets on another queue (q4aql): the rows are in place before it starts
    return cudaEventRecord(r.done, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
}
#endif

void Dflash2Drafter::note_rows(const int32_t* tok, int64_t n, int64_t pos0) {
    if (ring_pos_.size() != (size_t) kRing) ring_pos_.assign((size_t) kRing, -1);
    if (n <= 0 || pos0 < 0) return;
    if ((int64_t) seq_.size() < pos0 + n) seq_.resize((size_t) (pos0 + n), -1);   // (a gap below pos0 keeps its tokens or -1)
#if __has_include("strata/core/geometry_selected.hpp")
    if (ring_) ring_note(tok, n);
#endif
    for (int64_t i = 0; i < n; ++i) {
        const int64_t p = pos0 + i;
        seq_[(size_t) p] = tok[i];
        ring_pos_[(size_t) (p % kRing)] = p;
#if __has_include("strata/core/geometry_selected.hpp")
        if (n_full_ > 0 && high(tok[i])) last_high_ = std::max(last_high_, p);
#endif
    }
}

void Dflash2Drafter::note_rows(const int64_t* tok, int64_t n, int64_t pos0) {
    std::vector<int32_t> t((size_t) std::max<int64_t>(n, 0));
    for (int64_t i = 0; i < n; ++i) t[(size_t) i] = (int32_t) tok[i];
    note_rows(t.data(), n, pos0);
}

int64_t Dflash2Drafter::begin_request(const int64_t* ids, int64_t n_ids, int64_t resume) {
    if (ring_pos_.size() != (size_t) kRing) ring_pos_.assign((size_t) kRing, -1);
    resume = std::max<int64_t>(0, std::min(resume, n_ids));
    // the prefix the ring's sequence shares with this request (at most resume: from there on the request rewrites)
    int64_t m = 0;
    const int64_t cmp = std::min<int64_t>(resume, (int64_t) seq_.size());
    while (m < cmp && seq_[(size_t) m] == ids[m]) ++m;
    for (int64_t& rp : ring_pos_)
        if (rp >= m) rp = -1;   // built on other tokens (or about to be rewritten)
#if __has_include("strata/core/geometry_selected.hpp")
    if (ring_ && n_ids > 0) {   // the prompt's tokens (its last ones last: they stay longest)
        std::vector<int32_t> t((size_t) n_ids);
        for (int64_t i = 0; i < n_ids; ++i) t[(size_t) i] = (int32_t) ids[i];
        ring_note(t.data(), n_ids);
    }
#endif
    seq_.assign(ids, ids + n_ids);   // the target's session holds these tokens from here on (rows not written yet stay invalid in ring_pos_)
#if __has_include("strata/core/geometry_selected.hpp")
    last_high_ = -1;
    if (n_full_ > 0)
        for (int64_t p = std::max<int64_t>(0, n_ids - kHighWindow); p < n_ids; ++p)
            if (high(ids[p])) last_high_ = p;
#endif
    have_ctx_ = resume;
    check_ring_ = true;
    if (resume == 0) { floor_ = 0; return 0; }
    // the first round's window reaches back window_ - 1 rows from its anchor (resume or later); the rows below resume must be there
    const int64_t lo = std::max<int64_t>(0, resume - (int64_t) window_ + 1);
    int64_t f = lo;
    for (int64_t p = resume - 1; p >= lo; --p)
        if (ring_pos_[(size_t) (p % kRing)] != p) { f = p + 1; break; }
    floor_ = f <= lo ? 0 : f;   // every row of the window there: no floor
    return floor_;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    rows.resize((size_t) kRows * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug copy"; return false; }
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4tp2: the other card's part of a round (captured once on its stream): wait for the q8_1 rows, its vocabulary rows, the
// partials of its top-k blocks, published to this card through the mapped staging
void Dflash2Drafter::hs_record_peer(cudaStream_t cs, int f) {
    using namespace kernels;
    volatile uint32_t* hf = (volatile uint32_t*) hs_hd0_;
    const int64_t R = hs_rows(f);
    const int rows = (int) (R - hs_row0_[f]);
    wait_handoff((const uint32_t*) &hf[0], 1u, (uint32_t*) &hf[3], 100000000ull, cs);
    copy_from_mapped((float*) hs_xq0_, (const float*) (hs_hd0_ + 64), (int64_t) (hs_xq_bytes_ / 4), cs);
    native_mmvq(hs_type_, hs_w_[f], hs_xq0_, hs_logits0_, N_, rows, kDrafts, cs);
    df2_topk_part_range(hs_logits0_, rows, (int) R, hs_split_[f], kDf2TopBlocks - hs_split_[f], kDrafts, hs_scr0_, cs);
    handoff_publish((float*) (hs_hd0_ + 64 + hs_xq_bytes_), (const float*) hs_scr0_, (int64_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2, nullptr, 0,
                    nullptr, 0, hs_cnt0_, (uint32_t*) &hf[1], cs);
}

void Dflash2Drafter::hs_free() {
    hs_on_ = false;
    if (hs_dev_ >= 0) {
        const OnDevice on_peer(hs_dev_);
        if (hs_cs_) cudaStreamSynchronize(hs_cs_);
        for (cudaGraphExec_t& e : hs_exec_)
            if (e) cudaGraphExecDestroy(e);
        for (void* p : {(void*) hs_xq0_, (void*) hs_logits0_, (void*) hs_scr0_, (void*) hs_cnt0_})
            if (p) cudaFree(p);
        if (hs_cs_) cudaStreamDestroy(hs_cs_);
    }
    if (hs_cnt1_) { const OnDevice on(device_); cudaFree(hs_cnt1_); }
    if (hs_host_) cudaFreeHost(hs_host_);
    hs_exec_[0] = hs_exec_[1] = nullptr; hs_cs_ = nullptr; hs_xq0_ = nullptr; hs_logits0_ = nullptr; hs_scr0_ = nullptr; hs_cnt0_ = nullptr; hs_cnt1_ = nullptr;
    hs_host_ = hs_hd0_ = hs_hd1_ = nullptr;
    hs_dev_ = -1;
}

// [claude 12-13 DIAG] a GPU memory access fault aborts the process (HIP's handler): copy /proc/self/maps to stderr first, so
// the faulting address (dmesg) can be mapped to its allocation.  Async-signal-safe (open/read/write only).
#if !defined(_WIN32)   // [claude 12-18] #37: /proc/self/maps is Linux's; Windows builds have no dump
namespace {
void diag_maps_on_abort(int sig) {
    const int fd = ::open("/proc/self/maps", O_RDONLY);
    if (fd >= 0) {
        static const char h[] = "strata diag: /proc/self/maps at abort\n";
        (void) !::write(2, h, sizeof(h) - 1);
        char b[4096];
        for (ssize_t n; (n = ::read(fd, b, sizeof(b))) > 0;) (void) !::write(2, b, (size_t) n);
        ::close(fd);
    }
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}
}  // namespace
#endif
bool Dflash2Drafter::set_head_peer(int dev, int type, const void* const w[2], std::string& err) {
    using namespace kernels;
    static_assert(kDf2HeadBlocks == kDf2TopBlocks, "the head split's block count is df2_topk's");
    if (!bound_) { err = "dflash2 head split: the drafter is not bound"; return false; }
    if (dvocab_ != nullptr || dhead_ != nullptr) { err = "dflash2 head split: a draft vocabulary file names a subset of the head"; return false; }
    const int nsets = n_full_ > 0 ? 2 : 1;
    if (dev < 0 || dev == device_ || type != head_type_) { err = "dflash2 head split: the other card's rows are not this head's"; return false; }
    int64_t max_rows = 0;
    for (int f = 0; f < nsets; ++f) {
        const int64_t R = hs_rows(f), row0 = draft_head_row0(R), cs = (R + kDf2TopBlocks - 1) / kDf2TopBlocks;
        if (w[f] == nullptr || row0 <= 0 || row0 >= R || row0 % cs != 0) {
            err = "dflash2 head split: the other card's rows do not start on a top-k block edge of this head";
            return false;
        }
        max_rows = std::max<int64_t>(max_rows, R - row0);
    }
    hs_free();
    hs_dev_ = dev;
    for (int f = 0; f < nsets; ++f) {
        const int64_t R = hs_rows(f), cs = (R + kDf2TopBlocks - 1) / kDf2TopBlocks;
        hs_row0_[f] = draft_head_row0(R);
        hs_split_[f] = (int) (hs_row0_[f] / cs);
        hs_w_[f] = w[f];
    }
    hs_type_ = type;
    hs_xq_bytes_ = (native_q8_1_bytes(N_, kDrafts) + 255) / 256 * 256;
    const size_t part_bytes = (size_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2 * 4;
    const size_t host_bytes = 64 + hs_xq_bytes_ + part_bytes;
    bool ok = cudaHostAlloc((void**) &hs_host_, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
    if (ok) std::memset(hs_host_, 0, host_bytes);
    {
        const OnDevice on(device_);
        ok = ok && cudaHostGetDevicePointer((void**) &hs_hd1_, hs_host_, 0) == cudaSuccess && cudaMalloc((void**) &hs_cnt1_, 64) == cudaSuccess &&
             cudaMemset(hs_cnt1_, 0, 64) == cudaSuccess;
    }
    {
        const OnDevice on(dev);
        ok = ok && cudaHostGetDevicePointer((void**) &hs_hd0_, hs_host_, 0) == cudaSuccess &&
             cudaStreamCreateWithFlags(&hs_cs_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaMalloc((void**) &hs_xq0_, native_q8_1_bytes(N_, kRows) + 4096) == cudaSuccess &&
             cudaMalloc((void**) &hs_logits0_, (size_t) kDrafts * (size_t) max_rows * 4) == cudaSuccess &&
             cudaMalloc((void**) &hs_scr0_, part_bytes) == cudaSuccess && cudaMalloc((void**) &hs_cnt0_, 64) == cudaSuccess &&
             cudaMemset(hs_cnt0_, 0, 64) == cudaSuccess && cudaMemset(hs_xq0_, 0, native_q8_1_bytes(N_, kRows) + 4096) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess;
        for (int f = 0; ok && f < nsets; ++f) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(hs_cs_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try { hs_record_peer(hs_cs_, f); } catch (const std::exception& e) { err = std::string("dflash2 head split: ") + e.what(); ok = false; }
                const cudaError_t ce = cudaStreamEndCapture(hs_cs_, &graph);
                ok = ok && ce == cudaSuccess && cudaGraphInstantiate(&hs_exec_[f], graph, 0) == cudaSuccess;
                if (graph) cudaGraphDestroy(graph);
                if (ok) { cudaGraphUpload(hs_exec_[f], hs_cs_); ok = cudaStreamSynchronize(hs_cs_) == cudaSuccess; }
            } else ok = false;
        }
    }
    if (!ok) {
        if (err.empty()) err = std::string("dflash2 head split: the other card's buffers or graph: ") + cudaGetErrorString(cudaGetLastError());
        hs_free();
        return false;
    }
    hs_on_ = true;
    {   // [claude 12-13 DIAG] the head split's mapped flags/hand-off page (both cards read it): its address, and the maps dump on abort
        static std::atomic<bool> inst{false};
#if !defined(_WIN32)
        if (!inst.exchange(true)) ::signal(SIGABRT, diag_maps_on_abort);
#else
        (void) inst;
#endif
        std::fprintf(stderr, "strata dflash2: head split host block %p (%zu bytes), CUDA%d %p, CUDA%d %p\n", hs_host_, host_bytes, device_,
                     (void*) hs_hd1_, dev, (void*) hs_hd0_);
    }
    // the round graphs again (both sets), now with this card's part of the head
    const OnDevice on(device_);
    for (cudaGraphExec_t& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (cudaGraphExec_t& e : exec_full_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    if (graph_taps_ != nullptr && !prof_) {
        for (int i = 0; i < 8; ++i) h_meta_[i] = i;
        for (int f = 0; f < nsets; ++f) {
            use_full_ = f == 1;
            for (int n = 1; n <= kRows; ++n)
                if (!capture(n, graph_taps_, err)) { use_full_ = false; hs_free(); return false; }
        }
        use_full_ = false;
    }
    return true;
}
#endif

}  // namespace strata::core

#if __has_include("strata/core/geometry_selected.hpp")
namespace strata::core {
// ---- [claude ms-20261214] G4b: slot drafters (after upstream f70368b99 clone_alloc / clone_bind / copy_state_from) and one pass ----
bool Dflash2Drafter::clone_from(const Dflash2Drafter& parent, uint8_t* ring_mem, std::string& err) {
    if (parent.blob_ == nullptr || parent.device_ < 0 || !parent.bound_) { err = "dflash2: the parent drafter is not loaded and bound"; return false; }
    if (ring_mem == nullptr) { err = "dflash2: a slot drafter needs its ring's memory"; return false; }
#if __has_include("strata/core/geometry_selected.hpp")
    parent.clones_.push_back(this);   // [claude 12-19] the parent's ctx_wait drains this clone's pass (shared scratch)
    parent_ = &parent;
#endif
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    round_window_ = parent.window_; group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_;
    dyn_stride_ = parent.dyn_stride_; theta_ = parent.theta_; eps_ = parent.eps_; taps_ = parent.taps_; vocab_ = parent.vocab_;
    tensors_ = parent.tensors_;
    shared_ = true;
    hparent_ = &parent;   // [claude 12-17] the batched head split reads the parent's other-card rows
    // the parent's pack, head, embedding and round scratch
    blob_ = parent.blob_; embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; n_full_ = parent.n_full_; logits_ = parent.logits_;
#if __has_include("strata/core/geometry_selected.hpp")
    ring_ = parent.ring_;
#endif
    xq_ = parent.xq_; xqp_ = parent.xqp_; xdp_ = parent.xdp_; xqc_ = parent.xqc_; xdc_ = parent.xdc_;
    fcy_ = parent.fcy_; hctx_ = parent.hctx_; kc_ = parent.kc_; vc_ = parent.vc_; h_ = parent.h_; xn_ = parent.xn_; xc_ = parent.xc_;
    dyn_ = parent.dyn_; q_ = parent.q_; qn_ = parent.qn_; k_ = parent.k_; v_ = parent.v_; kblk_ = parent.kblk_; ao_ = parent.ao_;
    o_ = parent.o_; gate_ = parent.gate_; up_ = parent.up_; mlp_ = parent.mlp_; part_ = parent.part_; fn_ = parent.fn_;
    topval_ = parent.topval_; hsel_ = parent.hsel_; toptok_ = parent.toptok_; topscratch_ = parent.topscratch_;
    fused_ = parent.fused_; fmask_ = parent.fmask_; xqp2_ = parent.xqp2_; xdp2_ = parent.xdp2_; fcnt_ = parent.fcnt_;
    // its own: the ring (zeroed), the round staging and outputs, the RoPE tables, streams and events
    const uint64_t rb = (uint64_t) kRing * NKV_ * HD_ * 4;
    for (int l = 0; l < L_; ++l) { kring_[l] = (float*) (ring_mem + (2 * l) * rb); vring_[l] = (float*) (ring_mem + (2 * l + 1) * rb); }
    // (the ring is not touched here: its memory may hold the expert cache's experts until the slots take it; copy_state_from fills it)
    if (cudaMalloc((void**) &d_meta_, 32 * 4) != cudaSuccess || cudaMalloc((void**) &rt_ctx_, (size_t) kRows * 128 * 4) != cudaSuccess ||
        cudaMalloc((void**) &rt_blk_, (size_t) kRows * 128 * 4) != cudaSuccess) {
        err = "dflash2: a slot drafter's staging does not fit";
        return false;
    }
    cudaMemset(rt_ctx_, 0, (size_t) kRows * 128 * 4);
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;
    out_prob_ = (float*) dd + 16;
#if defined(STRATA_USE_HIP) && __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-18] the slot clones (the batched rounds run on slot 0's stream) honour STRATA_DF2_PRIO=1 like the parent: the round
    // runs beside the verifier's async batch commit on this card (0.70 ms of GPU work that slowed the round by ~0.3 ms)
    // [claude 12-23] ONE stream pair for all clones of a parent: a pair each (32 streams at 16 slots) filled HIP's whole high-priority
    // pool - 7 of the head card's 15 compute queues, on 8 hardware slots - for work that runs on slot 0's stream anyway
    if (!parent.clone_streams_) {
        auto sp = std::make_shared<CloneStreams>();
        const int pr = df2_prio_hi();
        if (pr != 0 ? (hipStreamCreateWithPriority(&sp->a, hipStreamNonBlocking, pr) != cudaSuccess ||
                       hipStreamCreateWithPriority(&sp->b, hipStreamNonBlocking, pr) != cudaSuccess)
                    : (cudaStreamCreateWithFlags(&sp->a, cudaStreamNonBlocking) != cudaSuccess ||
                       cudaStreamCreateWithFlags(&sp->b, cudaStreamNonBlocking) != cudaSuccess)) {
            err = "dflash2: stream";
            return false;
        }
        parent.clone_streams_ = std::move(sp);
    }
    own_streams_ = parent.clone_streams_;
    cs_ = own_streams_->a;
    cs2_ = own_streams_->b;
#else
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&cs2_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dflash2: stream";
        return false;
    }
#endif
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < 8; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: events"; return false; }
    vram_ = 0;
    bound_ = true;
    reset();
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    DF2_SLOT_GUARD("copy_state_from");
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();
    src.ctx_wait();   // [claude 12-19] the source slot's pass runs on the tap stream, not src.cs_   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    if (&src == this) return true;
    if (src.device_ != device_ || src.L_ != L_ || src.NKV_ != NKV_ || src.HD_ != HD_) { err = "dflash2: the two drafters are not alike"; return false; }
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(src.cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2: sync before a state copy"; return false; }
    const size_t ring_bytes = (size_t) kRing * NKV_ * HD_ * 4;
    for (int l = 0; l < L_; ++l)
        if (cudaMemcpyAsync(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: ring copy"; return false; }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: state copy: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    have_ctx_ = src.have_ctx_; floor_ = src.floor_; ring_pos_ = src.ring_pos_; seq_ = src.seq_; check_ring_ = src.check_ring_;
    last_high_ = src.last_high_;
    return true;
}

// draft()'s staging, without the head split (never on a clone), the profile or own-packet dispatch
bool Dflash2Drafter::round_stage(const float* taps, int n_new, int64_t pos0, int32_t anchor, bool& eager, std::string& err) {
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
    if (hs_on_ || prof_ != nullptr) { err = "dflash2: draft_many takes no head split or profile"; return false; }
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    if (n_full_ > 0 && high(anchor)) last_high_ = pos0 + n_new;
    use_full_ = n_full_ > 0 && last_high_ >= 0 && last_high_ + kHighWindow > pos0 + n_new;
    if (use_full_) ++full_rounds;
#if __has_include("strata/core/geometry_selected.hpp")
    graph_taps_ = taps;   // [claude 12-22] this slot's own round graph is captured where it is launched (round_launch): a batched round has no use for it
#else
    if (!DF2_EXEC[n_new]) {
        for (int i = 0; i < 8; ++i) h_meta_[i] = (int32_t) (pos0 + i);
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
#endif
    const int64_t s = pos0 + n_new;
    if (check_ring_) {
        check_ring_ = false;
        if (ring_pos_.size() == (size_t) kRing) {
            const int64_t lo = std::max<int64_t>(floor_, std::max<int64_t>(0, s - (int64_t) window_ + 1));
            for (int64_t p = pos0 - 1; p >= lo; --p)
                if (ring_pos_[(size_t) (p % kRing)] != p) { floor_ = p + 1; ++missing_floors; break; }
        }
    }
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) ((volatile int32_t*) h_out_)[i] = -1;
    eager = floor_ > 0 && floor_ > s - (int64_t) window_ + 1;
    if (eager) round_window_ = (int) std::max<int64_t>(1, s - floor_ + 1);
    h_meta_[18] = round_window_;   // [claude 12-15] the batched round's attention reads its window here
#if __has_include("strata/core/geometry_selected.hpp")
    static const int bwin = [] { const char* e = std::getenv("STRATA_DF2_BATCH_WINDOW"); return e ? std::atoi(e) : 0; }();   // [claude 12-24] measurement: a batched round looks back this far only
    if (bwin > 0 && bwin < round_window_) h_meta_[18] = bwin;
#endif
    return true;
}

bool Dflash2Drafter::round_launch(cudaStream_t cs, int n_new, std::string& err) {
    if (round_window_ != window_) {   // eager (round_stage): the round without its graph, its window from floor_
        ++eager_rounds;
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs);
        const bool ok = record_context(graph_taps_, n_new, cs, err) && record_block(cs, err);
        round_window_ = window_;
        return ok;
    }
#if __has_include("strata/core/geometry_selected.hpp")
    if (!DF2_EXEC[n_new] && !capture(n_new, graph_taps_, err)) return false;
#endif
    if (cudaGraphLaunch(DF2_EXEC[n_new], cs) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    return true;
}

void Dflash2Drafter::round_finish(int n_new, int64_t pos0, int32_t* drafts, float* probs) {
    for (int i = 0; i < kDrafts; ++i) {
        drafts[i] = ((volatile int32_t*) h_out_)[i];
        if (probs) probs[i] = ((volatile float*) h_out_)[16 + i];
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n_new);
    ++rounds;
}

bool Dflash2Drafter::wide_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_BATCH_DF2_WIDE"); return !(e && e[0] == '0'); }();
    return on;
}

uint64_t Dflash2Drafter::wide_bytes(int64_t max_rows) const {   // the head's q8_1 input rows (7), then their logits (7 rows of the largest head)
    // (called before bind - n_dvocab_ / n_full_ are not known yet: the caller's bound, 12-15 the first build sized it from them = 0 and
    // the logits ran over the next slot's session)
    const uint64_t xq = ((uint64_t) kDrafts * (uint64_t) (N_ / 32) * 36 + 255) / 256 * 256;
    return xq + (uint64_t) kDrafts * (uint64_t) std::max<int64_t>(max_rows, 1) * 4;
}

struct Dflash2Drafter::Batch {
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-22] any slot can be in a batched round: its index only names it (kMaxIdx), the row buffers bound how many draft at once
    static constexpr int kMaxIdx = 32;
    Dflash2Drafter* slot[kMaxIdx] = {};
    // the block's graph knows positions only (blk[n]: n drafting slots, position j = ds[j]): what belongs to a slot - its position words and its
    // rings' addresses - is staged per round, what it leaves for the head and the selector lies here by position
    static constexpr int kBS = kernels::kDf2BatchSlots;   // [claude 12-23] up to 16 of them, while their rows fit the 64 of the buffers (one draft: 2 rows each)
    static constexpr int kMetaWords = kBS * 32, kRowWords = kMetaWords + 8 * 2 * kBS * 2, kTabWords = kRowWords + 2 * 64;   ///< [position][32] words, then
                                             ///< [layer][k kBS, v kBS] addresses, then every block row's position [64] and token [64]
    int rows = kRows;                        ///< this round's block rows a slot: its rows lie at [position * rows ..) in hsel and gx, its drafts from + 1
    size_t rowb = 0;                         ///< a q8_1 row's bytes
    float* hsel_of(int i, int rank) const { return hsel + (size_t) (i * rows + 1) * (size_t) rank; }
    uint8_t* gx_of(int i) const { return gx + (size_t) (i * rows + 1) * rowb; }
    int32_t *h_tab = nullptr, *m_tab = nullptr, *d_tab = nullptr;
    // [claude 12-23] the context pass over all slots' rows: [64] Df2CtxRow, [64] positions, [layer][k 8, v 8] ring addresses; the fc's wide input
    static constexpr int kCtxWords = 64 * 4 + 64 + 8 * 2 * kBS * 2;
    int32_t *hc_tab = nullptr, *mc_tab = nullptr, *dc_tab = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    uint8_t* gx = nullptr;                   ///< [position][rows] the head's q8_1 rows
    float* hsel = nullptr;                   ///< [position][rows][rank] the selector's projection
#else
    Dflash2Drafter* slot[8] = {};
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    cudaGraphExec_t blk[kBS + 1][5] = {};   ///< [slots][block rows / 2]
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
    // [claude 12-24] the block as own packets (own_dispatch.hpp), by the stream it goes to (the first drafting slot's); a tape goes with its stream
    std::unordered_map<cudaStream_t, std::unique_ptr<OwnDispatch>> od;
    size_t blk_nodes[kBS + 1][5] = {};
#endif
#else
    cudaGraphExec_t blk[9] = {};
#endif
    // [claude 12-18] STRATA_DF2_COMPACT (default on): the block over the drafting slots only - position j is slot sel[j]
    // (identity for the wide-index layout); one graph per drafting set (bit mask of wide indices)
    int sel[8] = {0, 1, 2, 3, 4, 5, 6, 7};
#if !__has_include("strata/core/geometry_selected.hpp")
    cudaGraphExec_t blkm[256] = {};
#endif
    cudaStream_t cap = nullptr;
    bool alloc_ok = false;
    float *h = nullptr, *xn = nullptr, *fn = nullptr, *dyn = nullptr, *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *o = nullptr, *gate = nullptr, *up = nullptr, *mlp = nullptr, *rt = nullptr, *xd = nullptr, *xd2 = nullptr;
    uint8_t *xq = nullptr, *xq2 = nullptr;
    // [claude 12-17] the batched head split (STRATA_BATCH_DF2_HSPLIT=1): the other card's rows [row0, R) of the draft head for every group
    int hs_state = 0;                        ///< 0 not tried, 1 on, -1 off (setup failed)
    int hs_dev = -1;
    cudaStream_t hs_cs = nullptr;            ///< (other card)
    uint8_t* hs_host = nullptr;              ///< mapped: [0] q8_1 flag [1] partials flag [2] [3] wait errors; +64 the groups' q8_1 rows; then their partials
    uint8_t *hs_h1 = nullptr, *hs_h0 = nullptr;   ///< its device addresses on this card / the other
    uint8_t* hs_gx = nullptr;                ///< (this card) the groups' q8_1 rows gathered
    uint8_t* hs_xq0 = nullptr;               ///< (other card) the same
    float* hs_lg0 = nullptr;                 ///< (other card) [group][kDrafts][R - row0]
    uint32_t* hs_scr0 = nullptr;             ///< (other card) [group] partials
    uint32_t* hs_scr1 = nullptr;             ///< (this card) the same, by position
    void* hs_ran = nullptr;                  ///< [claude 12-25] the other card's queue the round's half went to (null: no split round to look at)
    int hs_late = 0;                         ///< rounds in a row in which a card waited in vain
    uint32_t *hs_cnt0 = nullptr, *hs_cnt1 = nullptr;
    size_t xqb = 0, partw = 0;               ///< a group's q8_1 bytes (256-aligned) and partial words
};
#if __has_include("strata/core/geometry_selected.hpp")
void Dflash2Drafter::leave_batch() {   // [claude 12-23] (~Dflash2Drafter)
    if (Batch* bt = batch_of(device_, false); bt != nullptr) {
        for (Dflash2Drafter*& d : bt->slot) if (d == this) d = nullptr;
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        if (cs_ != nullptr && bt->od.count(cs_) != 0) { (void) cudaStreamSynchronize(cs_); bt->od.erase(cs_); }
#endif
    }
}
#endif
#if __has_include("strata/core/geometry_selected.hpp")
#define DF2_HEAD_WIDE(type, ...) kernels::df2_head_wide_t(type, __VA_ARGS__)   // [claude 12-23] Q8_0 or Q6_K
#define DF2_HEAD_TAKES(type) kernels::df2_head_wide_takes(type)
#define DF2_KD_PARAM , int kd   // [claude 12-23] the draft rows a round's head, top-k and selector run over
#define DF2_KD_ARG , kd
#define DF2_BR_PARAM , int block_rows   // [claude 12-23] rows a slot in the batched block (even, 2 .. kRows): the anchor + the drafts asked for
#define DF2_BR_ARG , R
#define DF2_BR block_rows
#define DF2_KD kd
#else
#define DF2_HEAD_WIDE(type, ...) kernels::df2_head_wide(__VA_ARGS__)
#define DF2_HEAD_TAKES(type) ((type) == 8)
#define DF2_KD_PARAM
#define DF2_KD_ARG
#define DF2_BR_PARAM
#define DF2_BR_ARG
#define DF2_BR kRows
#define DF2_KD kDrafts
#endif
bool Dflash2Drafter::set_wide(int idx, uint64_t stride, int64_t max_rows, std::string& err) {
    if (!shared_ || !DF2_HEAD_TAKES(head_type_) || hs_on_ || N_ % 64 != 0 || kRing <= 0) { err = "dflash2: the wide head takes Q8_0, Q6_K, Q5_K and Q4_K heads, on a clone"; return false; }
    if (n_dvocab_ > max_rows || n_full_ > max_rows || ring_bytes() + wide_bytes(max_rows) > stride) { err = "dflash2: the wide head's area does not fit the slot"; return false; }
    const OnDevice on_device(device_);
    uint8_t* area = reinterpret_cast<uint8_t*>(kring_[0]) + ring_bytes();
    xq_ = area;
    logits_ = reinterpret_cast<float*>(area + ((uint64_t) kDrafts * (uint64_t) (N_ / 32) * 36 + 255) / 256 * 256);
    // its own selector and top-k buffers (the parent's would be overwritten by the next slot's round before this one's post graph)
    if (cudaMalloc((void**) &hsel_, (size_t) kDrafts * rank_ * 4) != cudaSuccess ||
        cudaMalloc((void**) &topval_, (size_t) kDrafts * 16 * 4) != cudaSuccess ||
        cudaMalloc((void**) &toptok_, (size_t) kDrafts * 16 * 4) != cudaSuccess ||
        cudaMalloc((void**) &topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2 * 4) != cudaSuccess) {
        err = "dflash2: a slot drafter's selector buffers do not fit";
        return false;
    }
    // [claude 12-15] and its own round scratch (the parent's sizes, ~3 MiB): the slots' rounds then run side by side on their own
    // streams (draft_many) - each round is mostly launch- and latency-bound small GEMMs, so they overlap
    {
        const size_t B = kRows;
        auto dev = [&](auto** p, size_t n) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess && cudaMemset(*p, 0, n * sizeof(T)) == cudaSuccess;
        };
        bool ok = dev(&xqp_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdp_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&xqc_, (size_t) 5 * N_ * 8 + 4096) &&
                  dev(&xdc_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, (size_t) L_ * B * NKV_ * HD_) &&
                  dev(&vc_, (size_t) L_ * B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) && dev(&xc_, B * N_) && dev(&dyn_, B * (size_t) dyn_stride_) &&
                  dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
                  dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) &&
                  dev(&mlp_, B * N_) && dev(&part_, (size_t) kernels::kDf2MaxChunks * (size_t) std::max(NH_ * kRows, 8 * 32) * 130) && dev(&fn_, B * N_);
        if (ok && fused_) ok = dev(&xqp2_, (size_t) 5 * N_ * 8 + 4096) && dev(&xdp2_, (size_t) 5 * N_ / 32 * 8 + 64) && dev(&fcnt_, 512);
        if (!ok) { err = "dflash2: a slot drafter's round scratch does not fit"; return false; }
    }
    wide_idx_ = idx;
    wide_stride_ = stride;
    wide_ = true;
#if __has_include("strata/core/geometry_selected.hpp")
    if (idx >= 0 && idx < Batch::kMaxIdx) batch_of(device_, true)->slot[idx] = this;
#else
    if (idx >= 0 && idx < 8) batch_of(device_, true)->slot[idx] = this;   // [claude 12-15] the batched round's slot table
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    if (idx == 0 && !batch_alloc(batch_of(device_, true), err)) return false;   // [claude 12-19] at startup, not at the first round
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture (post)"; return false; }
    try {
        kernels::df2_topk(logits_, (int) n_dvocab_, dvocab_, kDrafts, topscratch_, topval_, toptok_, cs_);
        kernels::df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off),
                            reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off), rank_, kDrafts, d_meta_ + 16,
                            out_tok_, out_prob_, cs_);
    } catch (const std::exception& e) {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(cs_, &g);
        if (g) cudaGraphDestroy(g);
        err = e.what();
        return false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec_post_, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2: capture (post): ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    return cudaStreamSynchronize(cs_) == cudaSuccess;
}

// [claude 12-15] the batched round.  Each drafting slot's context update stays its own (ctx_exec_: meta copy + record_context); the block -
// 8 rows a slot - runs for slots 0 .. G-1 in ONE graph: the GEMMs over all 8G rows at once (df2_gemm_wide, the weights read once), the
// row-wise steps over all rows, the conv (it reads the row before: per slot), the attention (each slot's ring) and the embedding per slot.
// A slot not drafting this window computes rows nobody reads (its own scratch only).  Drafts only steer verification: not bitwise the
// per-slot rounds.  STRATA_DF2_BATCH=0: the per-slot rounds.
Dflash2Drafter::Batch* Dflash2Drafter::batch_of(int device, bool create) {
    static std::mutex mu;
    static Batch* tab[64] = {};
    if (device < 0 || device >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (tab[device] == nullptr && create) tab[device] = new Batch();
    return tab[device];
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-19] the batched round's row buffers + its capture stream, once a card (64 rows).  Taken when slot 0's drafter registers
// (startup, inside the VRAM plan): taken lazily at the first batched round, a nearly full card (TP --batch 16 x 256K, streamed slot
// K/V) segfaulted inside hipStreamCreateWithFlags (gen-c16-256k, core 3425734) instead of returning an error
bool Dflash2Drafter::batch_alloc(Batch* bt, std::string& err) {
    if (bt->alloc_ok) return true;
    if (bt->slot[0] == nullptr) { err = "dflash2: the batched round has no slot 0"; return false; }
    {
        const OnDevice on_device(bt->slot[0]->device_);
        Dflash2Drafter* c0 = bt->slot[0];
        const size_t RB = (size_t) 8 * kRows, N = c0->N_, I = c0->I_, A = (size_t) c0->NH_ * c0->HD_, KV = (size_t) c0->NKV_ * c0->HD_;
        const size_t W = std::max({N, I, A});
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess && cudaMemset(*p, 0, cnt * sizeof(T)) == cudaSuccess;
        };
        const bool ok = dev(&bt->h, RB * N) && dev(&bt->xn, RB * N) && dev(&bt->fn, RB * N) && dev(&bt->dyn, RB * (size_t) c0->dyn_stride_) &&
                    dev(&bt->q, RB * A) && dev(&bt->qn, RB * A) && dev(&bt->k, RB * KV) && dev(&bt->v, RB * KV) && dev(&bt->kblk, RB * KV) &&
                    dev(&bt->o, RB * N) && dev(&bt->gate, RB * I) && dev(&bt->up, RB * I) && dev(&bt->mlp, RB * N) && dev(&bt->rt, RB * 128) &&
                    dev(&bt->xq, RB * W + 4096) && dev(&bt->xq2, RB * W + 4096) && dev(&bt->xd, RB * W / 32 + 64) && dev(&bt->xd2, RB * W / 32 + 64) &&
                    dev(&bt->gx, RB * (bt->rowb = N / 32 * 36)) && dev(&bt->hsel, RB * (size_t) c0->rank_) && dev(&bt->d_tab, (size_t) Batch::kTabWords) &&
                    cudaHostAlloc((void**) &bt->h_tab, (size_t) Batch::kTabWords * 4, cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostAlloc((void**) &bt->hc_tab, (size_t) Batch::kCtxWords * 4, cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostGetDevicePointer((void**) &bt->mc_tab, bt->hc_tab, 0) == cudaSuccess && dev(&bt->dc_tab, (size_t) Batch::kCtxWords) &&
                    dev(&bt->xqc, RB * c0->taps_.size() * N + 4096) && dev(&bt->xdc, RB * c0->taps_.size() * N / 32 + 64) &&
                    cudaHostGetDevicePointer((void**) &bt->m_tab, bt->h_tab, 0) == cudaSuccess &&
                    cudaStreamCreateWithFlags(&bt->cap, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) { err = "dflash2: the batched round's buffers do not fit"; return false; }
    }
    bt->alloc_ok = true;
    return true;
}
#endif
static bool h_meta_ok(const Dflash2Drafter*) { return true; }
bool Dflash2Drafter::full_head_tail(cudaStream_t cs, std::string& err, bool do_head) {
    try {   // record_block's tail for this slot's whole-head round (its xq_ / hsel_ written by the batched block)
        if (do_head) kernels::native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) DF2_HEAD_ROWS, kDrafts, cs);
        kernels::df2_topk(logits_, (int) DF2_HEAD_ROWS, dvocab_, kDrafts, topscratch_, topval_, toptok_, cs);
        kernels::df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off),
                            reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off), rank_, kDrafts, d_meta_ + 16,
                            out_tok_, out_prob_, cs);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-19] attempts a lazily captured drafter graph gets (STRATA_DF2_CAPTURE_RETRIES, default 3; 1 = no retry)
static int df2_capture_retries() {
    static const int v = [] { const char* e = std::getenv("STRATA_DF2_CAPTURE_RETRIES"); const int r = e ? std::atoi(e) : 3; return r < 1 ? 1 : r; }();
    return v;
}
#endif
bool Dflash2Drafter::capture_ctx(int n, std::string& err) {
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_wait();   // [claude 12-19] a context_async still reading h_meta_ / the taps
#endif
    if (ctx_exec_[n]) return true;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-19] a capture another thread's call invalidated mid-serve (1-GPU slot drafts, sg-on: "gemm_kv_ring: operation
    // failed due to a previous error during capture", then the stale error ended the engine at its next adaptive refill): clear
    // the error and capture again (df2_capture_retries attempts); a failure leaves no stale error behind
    for (int attempt = 0;; ++attempt) {
        std::string e2;
        if (capture_ctx_once(n, e2)) return true;
        (void) cudaGetLastError();
        if (attempt + 1 >= df2_capture_retries()) { err = e2; return false; }
        std::fprintf(stderr, "strata dflash2: a capture failed (%s) - capturing again (%d)\n", e2.c_str(), attempt + 1);
    }
}
bool Dflash2Drafter::capture_ctx_once(int n, std::string& err) {
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture (ctx)"; return false; }
    const bool ok = recorded("dflash2 (ctx)", err, [&] {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        return record_context(graph_taps_, n, cs_, err);
    });
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess || cudaGraphInstantiate(&ctx_exec_[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
#if __has_include("strata/core/geometry_selected.hpp")
        ctx_exec_[n] = nullptr;
#endif
        if (err.empty()) err = std::string("dflash2: capture (ctx): ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    return true;
}
bool Dflash2Drafter::record_block_batched(Batch& b, int G, cudaStream_t cs, std::string& err DF2_BR_PARAM) {
    using namespace kernels;
    Dflash2Drafter* c0 = b.slot[b.sel[0]];
    const int N = c0->N_, I = c0->I_, NH = c0->NH_, NKV = c0->NKV_, HD = c0->HD_, ds = c0->dyn_stride_, R = DF2_BR, B = R * G, A = NH * HD;
    auto gw = [&](std::initializer_list<const char*> names, std::initializer_list<float*> outs, const uint8_t* xq, const float* xd) {
        Df2Mat mats[3];
        int nm = 0, n_in = 0;
        auto o = outs.begin();
        for (const char* name : names) {
            const Tensor& t = c0->find(name);
            mats[nm] = Df2Mat{c0->blob_ + t.off, *o++, (int) t.rows};
            if (nm == 0) n_in = (int) t.cols;
            ++nm;
        }
        if (df2_gemm_wide(mats, nm, xq, xd, n_in, B, cs)) return;
        for (int c = 0; c < B; c += 8) {   // another card: the 8-column GEMM a slot at a time
            Df2Mat m2[3];
            for (int i = 0; i < nm; ++i) m2[i] = Df2Mat{mats[i].w, mats[i].y + (size_t) c * mats[i].n_out, mats[i].n_out};
            df2_gemm(m2, nm, xq + (size_t) c * n_in, xd + (size_t) c * (n_in / 32), n_in, 8, cs);
        }
    };
    try {
        for (int i = 0; i < G; ++i) {
#if __has_include("strata/core/geometry_selected.hpp")
            if (i > 0) break;   // every slot's rows at once
            copy_i32_from_mapped(b.d_tab, b.m_tab, Batch::kTabWords, cs);
            df2_rope_table(b.d_tab + Batch::kRowWords, B, c0->theta_, b.rt, cs);
            c0->embed_(b.d_tab + Batch::kRowWords + 64, B, b.h, cs);
#else
            Dflash2Drafter* c = b.slot[b.sel[i]];
            df2_rope_table(c->d_meta_ + 8, R, c->theta_, b.rt + (size_t) i * R * 128, cs);
            c->embed_(c->d_meta_ + 24, R, b.h + (size_t) i * R * N, cs);
#endif
        }
        df2_rms_quant(b.h, c0->f32("layers.0.input_layernorm.weight"), b.xn, B, N, c0->eps_, b.xq, b.xd, cs);
        for (int l = 0; l < DF2_LAYERS(c0->L_); ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = c0->f32(p + "attention_conv.base_kernel");
            const float* base_m = c0->f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight", gp = p + "mlp.gate_proj.weight", upp = p + "mlp.up_proj.weight", dp = p + "mlp.down_proj.weight";
            gw({akp.c_str()}, {b.dyn}, b.xq, b.xd);
            df2_conv_quant(b.xn, b.dyn, ds, base_a, B, N, c0->group_, b.xq2, b.xd2, cs DF2_BR_ARG);   // every slot's rows (a slot's row 0 has no predecessor)
            gw({qp.c_str(), kp.c_str(), vp.c_str()}, {b.q, b.k, b.v}, b.xq2, b.xd2);
            df2_norm_rope_qk(b.q, b.k, c0->f32(p + "self_attn.q_norm.weight"), c0->f32(p + "self_attn.k_norm.weight"), b.rt, b.qn, b.kblk, B, NH, NKV, c0->eps_, cs);
#if __has_include("strata/core/geometry_selected.hpp")
            float* pt[Batch::kBS];
            for (int i = 0; i < G; ++i) pt[i] = b.slot[i]->part_;   // scratch of the round: any slot's
            const unsigned long long* rings = reinterpret_cast<const unsigned long long*>(b.d_tab + Batch::kMetaWords) + 2 * Batch::kBS * l;
            if (!df2_attention_qwen4_rings(G, b.qn, (long long) R * A, rings, b.kblk, b.v, (long long) R * NKV * HD, b.d_tab + 17, kRing, pt, b.xq,
                                           (long long) R * A, b.xd, (long long) R * (A / 32), cs, R))
                throw std::runtime_error("dflash2: the batched attention does not take this drafter");
#else
            const float* kr[8]; const float* vr[8]; const int32_t* an[8]; float* pt[8];
            for (int i = 0; i < G && i < 8; ++i) {
                Dflash2Drafter* c = b.slot[b.sel[i]];
                kr[i] = c->kring_[l]; vr[i] = c->vring_[l]; an[i] = c->d_meta_ + 17; pt[i] = c->part_;
            }
            // [claude 12-18] every slot's attention in one launch pair (bitwise the per-slot launches)
            if (!(NKV == 2 && NH / NKV == 8 &&
                  df2_attention_qwen4_many(G, b.qn, (long long) R * A, kr, vr, b.kblk, b.v, (long long) R * NKV * HD, an, kRing, pt, b.xq,
                                           (long long) R * A, b.xd, (long long) R * (A / 32), cs)))
            for (int i = 0; i < G; ++i) {
                Dflash2Drafter* c = b.slot[b.sel[i]];
                df2_attention_gqa(NKV, NH / NKV, b.qn + (size_t) i * R * A, c->kring_[l], c->vring_[l], b.kblk + (size_t) i * R * NKV * HD,
                                  b.v + (size_t) i * R * NKV * HD, c->d_meta_ + 17, kRing, -1, c->part_, b.xq + (size_t) i * R * A,
                                  b.xd + (size_t) i * R * (A / 32), cs);
            }
#endif
            gw({op.c_str()}, {b.o}, b.xq, b.xd);
            df2_conv_rms_quant(b.o, b.dyn + ds / 2, ds, base_a + 2 * N, b.h, c0->f32(p + "post_attention_layernorm.weight"), b.xn, B, N, c0->group_,
                               c0->eps_, b.xq, b.xd, cs DF2_BR_ARG);
            gw({mkp.c_str()}, {b.dyn}, b.xq, b.xd);
            df2_conv_quant(b.xn, b.dyn, ds, base_m, B, N, c0->group_, b.xq2, b.xd2, cs DF2_BR_ARG);
            gw({gp.c_str(), upp.c_str()}, {b.gate, b.up}, b.xq2, b.xd2);
            df2_swiglu_quant(b.gate, b.up, B, I, b.xq, b.xd, cs);
            gw({dp.c_str()}, {b.mlp}, b.xq, b.xd);
            const std::string next_gamma = l + 1 < DF2_LAYERS(c0->L_) ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            float* dst = l + 1 < DF2_LAYERS(c0->L_) ? b.xn : b.fn;
            df2_conv_rms_quant(b.mlp, b.dyn + ds / 2, ds, base_m + 2 * N, b.h, c0->f32(next_gamma), dst, B, N, c0->group_, c0->eps_, b.xq, b.xd, cs DF2_BR_ARG);
        }
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude 12-23] every row at once (a slot's drafts are its rows from 1 on): the head's q8_1, the selector's projection
        for (int c = 0; c < B; c += 32) native_quantize_q8_1(b.fn + (size_t) c * N, b.gx + (size_t) c * b.rowb, N, std::min(32, B - c), cs);
        df2_quant_rows(b.fn, N, B, b.xq, b.xd, cs);
        gw({"candidate_selector.hidden_projection.weight"}, {b.hsel}, b.xq, b.xd);
#else
        for (int i = 0; i < G; ++i) {   // each slot's draft rows 1..7: the head's q8_1 (its wide area) and the selector projection
            const float* rows = b.fn + (size_t) (i * R + 1) * N;
            Dflash2Drafter* c = b.slot[b.sel[i]];
            float* const hsel = c->hsel_;
            native_quantize_q8_1(rows, c->xq_, N, kDrafts, cs);
            df2_quant_rows(rows, N, kDrafts, c->xqp_, c->xdp_, cs);
            c->gemm({"candidate_selector.hidden_projection.weight"}, {hsel}, kDrafts, cs, c->xqp_, c->xdp_);
        }
#endif
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-24] context_many: its input table and the block's scratch are the batched round's, so whatever uses either next waits for the pass
namespace { cudaEvent_t g_cm_ev = nullptr; bool g_cm_pending = false; }
void Dflash2Drafter::ctx_many_wait() {
    if (!g_cm_pending) return;
    cudaEventSynchronize(g_cm_ev);
    g_cm_pending = false;
}
std::function<void(int, int, int32_t*)> Dflash2Drafter::first_drafts;
static int first_base = 0;   // draft_many in chunks: the chunk's first drafter in the caller's list (it waits for the round, so one value will do)
void* Dflash2Drafter::peer_queue = nullptr;
bool Dflash2Drafter::context_many(Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0, cudaStream_t cs, std::string& err) {
    if (n < 1) return true;
    const OnDevice on_device(ds[0]->device_);
    for (int i = 0; i < n; ++i) ds[i]->ctx_wait();
    Batch* bt = batch_of(ds[0]->device_, false);
    if (bt == nullptr || !batch_alloc(bt, err)) { if (err.empty()) err = "dflash2: context_many: no batched round here"; return false; }
    if (g_cm_ev == nullptr && cudaEventCreateWithFlags(&g_cm_ev, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: context_many: event"; return false; }
    if (!batch_context(*bt, ds, n, taps, n_new, pos0, cs, err)) { if (err.empty()) err = "dflash2: context_many: not on this card"; return false; }
    if (cudaEventRecord(g_cm_ev, cs) != cudaSuccess) { err = "dflash2: context_many: event record"; return false; }
    g_cm_pending = true;
    (void) cudaStreamQuery(cs);
    for (int i = 0; i < n; ++i) ds[i]->have_ctx_ = std::max<int64_t>(ds[i]->have_ctx_, pos0[i] + n_new[i]);
    return true;
}
bool Dflash2Drafter::batch_context(Batch& b, Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0,
                                   cudaStream_t cs, std::string& err) {
    using namespace kernels;
    static const bool on = [] { const char* e = std::getenv("STRATA_DF2_CTX_BATCH"); return !(e && e[0] == '0'); }();
    Dflash2Drafter* c0 = ds[0];
    const int N = c0->N_, tap_n = (int) c0->taps_.size() * N;
    int T = 0;
    for (int i = 0; i < n; ++i) T += n_new[i];
    if (!on || n > Batch::kBS || T < 1 || T > 64 || c0->L_ > 8 || skip_part("ctx")) return false;
    auto* rows = reinterpret_cast<Df2CtxRow*>(b.hc_tab);
    int32_t* pos = b.hc_tab + 64 * 4;
    auto* rings = reinterpret_cast<unsigned long long*>(b.hc_tab + 64 * 5);
    for (int i = 0, r = 0; i < n; ++i)
        for (int j = 0; j < n_new[i]; ++j, ++r) {
            rows[r] = Df2CtxRow{(unsigned long long) (uintptr_t) (taps[i] + (size_t) j * tap_n), (int32_t) (pos0[i] + j), i};
            pos[r] = (int32_t) (pos0[i] + j);
        }
    for (int l = 0; l < c0->L_; ++l)
        for (int i = 0; i < n; ++i) {
            rings[2 * Batch::kBS * l + i] = (unsigned long long) (uintptr_t) ds[i]->kring_[l];
            rings[2 * Batch::kBS * l + Batch::kBS + i] = (unsigned long long) (uintptr_t) ds[i]->vring_[l];
        }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const auto* drows = reinterpret_cast<const Df2CtxRow*>(b.dc_tab);
    const auto* drings = reinterpret_cast<const unsigned long long*>(b.dc_tab + 64 * 5);
    auto m = [&](const std::string& name, float* y) { const Tensor& t = c0->find(name.c_str()); return Df2Mat{c0->blob_ + t.off, y, (int) t.rows}; };
    try {
        copy_i32_from_mapped(b.dc_tab, b.mc_tab, Batch::kCtxWords, cs);
        df2_rope_table(b.dc_tab + 64 * 4, T, c0->theta_, b.rt, cs);
        df2_quant_rows_at(drows, tap_n, T, b.xqc, b.xdc, cs);
        const Df2Mat fc = m("fc.weight", b.o);
        if (!df2_gemm_wide(&fc, 1, b.xqc, b.xdc, tap_n, T, cs)) return false;   // (another card: nothing written yet that the slots' passes do not write again)
        df2_rms_quant(b.o, c0->f32("hidden_norm.weight"), nullptr, T, N, c0->eps_, b.xq, b.xd, cs);
        for (int l = 0; l < c0->L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".self_attn.";
            const Df2Mat kv[2] = {m(p + "k_proj.weight", b.k), m(p + "v_proj.weight", b.v)};
            if (!df2_gemm_wide(kv, 2, b.xq, b.xd, N, T, cs)) throw std::runtime_error("the batched context's keys and values");
            df2_kv_ring_at(b.k, b.v, c0->f32(p + "k_norm.weight"), drows, drings + 2 * Batch::kBS * l, b.rt, kRing, T, c0->NKV_, c0->eps_, cs);
        }
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
    return true;
}
#endif

// [claude 12-17] the batched round's head over two cards (Codex c4800 #4): this card the rows [0, row0) of every group's wide head, the
// parent's other card (set_head_peer's rows [row0, R)) the rest; each side its partial top-k blocks, merged here per slot (df2_topk_merge2,
// the same picks as df2_topk over the whole row), then each slot's selector.  Proposals only.  False + empty err: not applicable.
#if __has_include("strata/core/geometry_selected.hpp")
// the list another drafter's first drafts are put in while the round runs (first_drafts); given: null where there is none
static bool first_list(int n, const int32_t*& dev, float& below, const int32_t*& given, std::string& err) {
    given = nullptr;
    if (!Dflash2Drafter::first_drafts) return true;
    static int32_t *h_first = nullptr, *m_first = nullptr;
    if (h_first == nullptr && (cudaHostAlloc((void**) &h_first, 64 * 4, cudaHostAllocMapped) != cudaSuccess ||
                               cudaHostGetDevicePointer((void**) &m_first, h_first, 0) != cudaSuccess)) { err = "dflash2: the first drafts' list"; return false; }
    for (int i = 0; i < n; ++i) h_first[i] = -1;
    dev = m_first;
    // where this drafter is sure of its own first draft it keeps it (0.8, replayed on 15 texts: 4 streams +0.8..1.5 %); 2: never
    static const float own_from = [] { const char* e = std::getenv("STRATA_DF2_FIRST_OWN"); return e ? (float) std::atof(e) : 0.8f; }();
    below = own_from;
    given = h_first;
    return true;
}
#endif
bool Dflash2Drafter::batch_head_split(Batch& b, Dflash2Drafter* const* ds, int n, const Dflash2Drafter* w0, int gmax, cudaStream_t cs, std::string& err DF2_KD_PARAM) {
    using namespace kernels;
    const Dflash2Drafter* hp = w0->hparent_;
    static bool said = false;
    auto no = [&](const char* why) {
        if (!said) { said = true; std::fprintf(stderr, "strata dflash2: batched head split not applicable: %s\n", why); }
        return false;
    };
    if (b.hs_state < 0) return false;
    if (hp == nullptr) return no("no parent");
    if (!hp->hs_on_ || hp->hs_w_[0] == nullptr) return no("the parent has no head split");
    if (hp->hs_type_ != w0->head_type_) return no("head type");
    const bool cpt = gmax < 0;   // [claude 12-18] STRATA_DF2_COMPACT: n groups, group j = ds[j] (gathered), else wide indices 0 .. gmax
    if ((cpt ? n : gmax + 1) > 8) return no("groups");
    const int64_t R = w0->n_dvocab_, row0 = hp->hs_row0_[0], rp = R - row0;
    const int split = hp->hs_split_[0], G = cpt ? n : gmax + 1;
    if (R != hp->hs_rows(0) || row0 <= 0 || rp <= 0) return no("rows");
    if (b.hs_state == 0) {   // setup once
        b.hs_state = -1;
        b.hs_dev = hp->hs_dev_;
        b.xqb = ((size_t) kDrafts * (size_t) (w0->N_ / 32) * 36 + 255) / 256 * 256;
        b.partw = (size_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2;
        const size_t host_bytes = 64 + 8 * b.xqb + 8 * b.partw * 4;
        bool ok = cudaHostAlloc((void**) &b.hs_host, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
        if (ok) std::memset(b.hs_host, 0, host_bytes);
        {
            const OnDevice on(w0->device_);
            ok = ok && cudaHostGetDevicePointer((void**) &b.hs_h1, b.hs_host, 0) == cudaSuccess && cudaMalloc((void**) &b.hs_cnt1, 64) == cudaSuccess &&
                 cudaMemset(b.hs_cnt1, 0, 64) == cudaSuccess && cudaMalloc((void**) &b.hs_gx, 8 * b.xqb) == cudaSuccess;
        }
        {
            const OnDevice on(b.hs_dev);
            ok = ok && cudaHostGetDevicePointer((void**) &b.hs_h0, b.hs_host, 0) == cudaSuccess &&
#if defined(STRATA_USE_HIP) && __has_include("strata/core/geometry_selected.hpp")
                 (df2_prio_hi() != 0 ? hipStreamCreateWithPriority(&b.hs_cs, hipStreamNonBlocking, df2_prio_hi()) == cudaSuccess
                                     : cudaStreamCreateWithFlags(&b.hs_cs, cudaStreamNonBlocking) == cudaSuccess) &&   // [claude 12-18] STRATA_DF2_PRIO
#else
                 cudaStreamCreateWithFlags(&b.hs_cs, cudaStreamNonBlocking) == cudaSuccess &&
#endif
                 cudaMalloc((void**) &b.hs_xq0, 8 * b.xqb) == cudaSuccess &&
                 cudaMalloc((void**) &b.hs_lg0, (size_t) 8 * kDrafts * (size_t) rp * 4) == cudaSuccess &&
                 cudaMalloc((void**) &b.hs_scr0, 8 * b.partw * 4) == cudaSuccess && cudaMalloc((void**) &b.hs_cnt0, 64) == cudaSuccess &&
                 cudaMemset(b.hs_cnt0, 0, 64) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata dflash2: the batched head split could not set up (one card's head)\n");
            return false;
        }
        b.hs_state = 1;
        std::fprintf(stderr, "strata dflash2: batched head split on: CUDA%d rows [0, %lld), CUDA%d rows [%lld, %lld) of every slot's head\n",
                     w0->device_, (long long) row0, b.hs_dev, (long long) row0, (long long) R);
    }
    for (int i = 0; i < n; ++i)
        if (ds[i]->wide_ && ds[i]->use_full_) return false;   // (mixed rounds take the whole-head path above)
    // [claude 12-18] STRATA_DF2_HS_TIME=1 (measurement): the head split's stages on each card, summed (events read one call late:
    // draft_many synchronized the last round's)
    static const bool hst = [] { const char* e = std::getenv("STRATA_DF2_HS_TIME"); return e && e[0] == '1'; }();
    static cudaEvent_t he0[4] = {}, he1[5] = {};
    static double hs0[3] = {}, hs1[4] = {};
    static long hn = 0;
    if (hst) {
        if (he0[0] == nullptr) {
            { const OnDevice on(b.hs_dev); for (auto& e : he0) cudaEventCreate(&e); }
            { const OnDevice on(w0->device_); for (auto& e : he1) cudaEventCreate(&e); }
        } else {
            float t = 0;
            for (int k = 0; k < 3; ++k) if (cudaEventElapsedTime(&t, he0[k], he0[k + 1]) == cudaSuccess) hs0[k] += t;
            for (int k = 0; k < 4; ++k) if (cudaEventElapsedTime(&t, he1[k], he1[k + 1]) == cudaSuccess) hs1[k] += t;
            (void) cudaGetLastError();
            if (++hn % 200 == 0)
                std::fprintf(stderr, "strata dflash2 head split (STRATA_DF2_HS_TIME, %ld rounds, ms): other card: wait %.3f, head %.3f, top-k + publish %.3f; "
                                     "head card: gather + publish + head %.3f, top-k %.3f, wait %.3f, merge + select %.3f\n",
                             hn, hs0[0] / hn, hs0[1] / hn, hs0[2] / hn, hs1[0] / hn, hs1[1] / hn, hs1[2] / hn, hs1[3] / hn);
        }
    }
    volatile uint32_t* hf = (volatile uint32_t*) b.hs_host;
#if __has_include("strata/core/geometry_selected.hpp")
    if (b.hs_ran != nullptr) {   // the last round ended on an error between the cards' halves
        const OnDevice on(b.hs_dev);
        if (cudaStreamSynchronize((cudaStream_t) b.hs_ran) != cudaSuccess) { err = std::string("dflash2 head split: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        b.hs_ran = nullptr;
    }
#endif
    for (int i = 0; i < 4; ++i) hf[i] = 0u;   // both cards finished the last round (draft_many synchronizes)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if __has_include("strata/core/geometry_selected.hpp")
    if (cpt && peer_queue != nullptr) {   // [claude 12-25] the drafting slots by position, every pick step one launch for all of them
        cudaStream_t ps = (cudaStream_t) peer_queue;
        const int64_t gxs = (int64_t) ((size_t) b.rows * b.rowb), base = 64 + 8 * (int64_t) b.xqb;   // a slot's rows lie b.rows apart: sent as they are
        if (gxs > (int64_t) b.xqb) return no("the rows' layout");
        const int64_t send = (G - 1) * gxs + kd * (int64_t) b.rowb;
        // everything that can fail for memory comes before the first launch: the other card's half waits for this one's rows
        if (b.hs_scr1 == nullptr && cudaMalloc((void**) &b.hs_scr1, 8 * b.partw * 4) != cudaSuccess) { (void) cudaGetLastError(); b.hs_scr1 = nullptr; b.hs_state = -1; return no("no memory for the partials"); }
        Df2PickSlots z{};
        const int32_t* given = nullptr;
        if (!first_list(n, z.first, z.first_below, given, err)) return false;
        b.hs_ran = ps;
        try {
            {
                const OnDevice on(b.hs_dev);
                uint32_t* f0 = (uint32_t*) b.hs_h0;
                if (hst) cudaEventRecord(he0[0], ps);
                wait_handoff(f0 + 0, 1u, f0 + 3, 100000000ull, ps);
                if (hst) cudaEventRecord(he0[1], ps);
                copy_from_mapped((float*) b.hs_xq0, (const float*) (b.hs_h0 + 64), send / 4, ps);
                DF2_HEAD_WIDE(hp->hs_type_, hp->hs_w_[0], b.hs_xq0, gxs, b.hs_lg0, (int64_t) kDrafts * rp * 4, rp, (int) rp, w0->N_, G, kd, ps);
                if (hst) cudaEventRecord(he0[2], ps);
                df2_topk_part_range_slots(b.hs_lg0, (int64_t) kDrafts * rp, rp, (int) R, split, kDf2TopBlocks - split, kd, G, b.hs_scr0, (int64_t) b.partw, ps);
                handoff_publish((float*) (b.hs_h0 + base), (const float*) b.hs_scr0, (int64_t) (G * b.partw), nullptr, 0, nullptr, 0, b.hs_cnt0, f0 + 1, ps);
                if (hst) cudaEventRecord(he0[3], ps);
                (void) cudaStreamQuery(ps);
            }
            const Dflash2Drafter* f = ds[0];
            float* lg = (float*) ((uint8_t*) f->logits_ - (int64_t) f->wide_idx_ * (int64_t) f->wide_stride_);
            uint32_t* f1 = (uint32_t*) b.hs_h1;
            if (hst) cudaEventRecord(he1[0], cs);
            handoff_publish((float*) (b.hs_h1 + 64), (const float*) b.gx_of(0), send / 4, nullptr, 0, nullptr, 0, b.hs_cnt1, f1 + 0, cs);
            DF2_HEAD_WIDE(w0->head_type_, w0->head_w_, b.gx_of(0), gxs, lg, (int64_t) f->wide_stride_, R, (int) row0, w0->N_, G, kd, cs);
            if (hst) cudaEventRecord(he1[1], cs);
            df2_topk_part_range_slots(lg, (int64_t) f->wide_stride_ / 4, R, (int) R, 0, split, kd, G, b.hs_scr1, (int64_t) b.partw, cs);
            if (hst) cudaEventRecord(he1[2], cs);
            wait_handoff(f1 + 1, 1u, f1 + 2, 100000000ull, cs);
            if (hst) cudaEventRecord(he1[3], cs);
            for (int i = 0; i < n; ++i) {
                Dflash2Drafter* d = ds[i];
                z.val[i] = d->topval_; z.tok[i] = d->toptok_; z.hp[i] = b.hsel_of(i, d->rank_); z.anchor[i] = b.d_tab + 32 * i + 16;
                z.out_tok[i] = d->out_tok_; z.out_prob[i] = d->out_prob_;
            }
            z.idx_map = f->dvocab_; z.rank = f->rank_; z.rows = kd;
            z.pred_cb = reinterpret_cast<const uint16_t*>(f->blob_ + f->find("candidate_selector.predecessor_codebook").off);
            z.succ_cb = reinterpret_cast<const uint16_t*>(f->blob_ + f->find("candidate_selector.successor_codebook").off);
            struct Arg { int n; int32_t* f; } a{n, const_cast<int32_t*>(given)};
            df2_pick_slots_split(z, n, b.hs_scr1, (int64_t) b.partw, (const uint32_t*) (b.hs_h1 + base), (int64_t) b.partw, split, cs,
                                 given == nullptr ? nullptr : +[](void* p) { auto* q = static_cast<Arg*>(p); first_drafts(first_base, q->n, q->f); std::atomic_thread_fence(std::memory_order_seq_cst); }, &a);
            if (hst) cudaEventRecord(he1[4], cs);
        } catch (const std::exception& e) {
            err = std::string("dflash2 batched head split: ") + e.what();
            return false;
        }
        return true;
    }
    b.hs_ran = b.hs_cs;
#endif
    try {
        {   // the other card: wait for the rows, its rows of every group's head, its partials, publish
            const OnDevice on(b.hs_dev);
            uint32_t* f0 = (uint32_t*) b.hs_h0;
            if (hst) cudaEventRecord(he0[0], b.hs_cs);
            wait_handoff(f0 + 0, 1u, f0 + 3, 100000000ull, b.hs_cs);
            if (hst) cudaEventRecord(he0[1], b.hs_cs);
            copy_from_mapped((float*) b.hs_xq0, (const float*) (b.hs_h0 + 64), (int64_t) (G * b.xqb / 4), b.hs_cs);
            DF2_HEAD_WIDE(hp->hs_type_, hp->hs_w_[0], b.hs_xq0, (int64_t) b.xqb, b.hs_lg0, (int64_t) kDrafts * rp * 4, rp, (int) rp, w0->N_, G, DF2_KD, b.hs_cs);
            if (hst) cudaEventRecord(he0[2], b.hs_cs);
            for (int g = 0; g < G; ++g)
                df2_topk_part_range(b.hs_lg0 + (size_t) g * kDrafts * (size_t) rp, rp, (int) R, split, kDf2TopBlocks - split, DF2_KD,
                                    b.hs_scr0 + (size_t) g * b.partw, b.hs_cs);
            handoff_publish((float*) (b.hs_h0 + 64 + 8 * b.xqb), (const float*) b.hs_scr0, (int64_t) (G * b.partw), nullptr, 0, nullptr, 0,
                            b.hs_cnt0, f0 + 1, b.hs_cs);
            if (hst) cudaEventRecord(he0[3], b.hs_cs);
        }
        // this card: the groups' rows out, its rows of the head, its partials, the merge and the selector per slot
        const int64_t back = (int64_t) w0->wide_idx_ * (int64_t) w0->wide_stride_;
        const uint8_t* x0 = (const uint8_t*) w0->xq_ - back;
        if (hst) cudaEventRecord(he1[0], cs);
        const size_t rowb = (size_t) kDrafts * (size_t) (w0->N_ / 32) * 36;
        if (cpt) {
#if __has_include("strata/core/geometry_selected.hpp")
            if (cudaMemcpy2DAsync(b.hs_gx, b.xqb, b.gx_of(0), (size_t) b.rows * b.rowb, (size_t) kd * b.rowb, G, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) { err = "dflash2 batched head split: the rows' gather"; return false; }
#else
            for (int j = 0; j < G; ++j)
                if (cudaMemcpyAsync(b.hs_gx + (size_t) j * b.xqb, ds[j]->xq_, rowb, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "dflash2 batched head split: the rows' gather";
                    return false;
                }
#endif
        } else if (cudaMemcpy2DAsync(b.hs_gx, b.xqb, x0, w0->wide_stride_, rowb, G, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "dflash2 batched head split: the rows' gather";
            return false;
        }
        uint32_t* f1 = (uint32_t*) b.hs_h1;
        handoff_publish((float*) (b.hs_h1 + 64), (const float*) b.hs_gx, (int64_t) (G * b.xqb / 4), nullptr, 0, nullptr, 0, b.hs_cnt1, f1 + 0, cs);
        float* lg_base = (float*) ((uint8_t*) w0->logits_ - back);   // group g's logits at + g x wide_stride
        DF2_HEAD_WIDE(w0->head_type_, w0->head_w_, cpt ? b.hs_gx : x0, cpt ? (int64_t) b.xqb : (int64_t) w0->wide_stride_, lg_base, (int64_t) w0->wide_stride_, R,
                      (int) row0, w0->N_, G, DF2_KD, cs);
        if (hst) cudaEventRecord(he1[1], cs);
        for (int i = 0; i < n; ++i)
            if (ds[i]->wide_ && !ds[i]->use_full_)
                df2_topk_part_range(cpt ? (float*) ((uint8_t*) lg_base + (size_t) i * w0->wide_stride_) : ds[i]->logits_, R, (int) R, 0, split, DF2_KD,
                                    ds[i]->topscratch_, cs);
        if (hst) cudaEventRecord(he1[2], cs);
        wait_handoff(f1 + 1, 1u, f1 + 2, 100000000ull, cs);
        if (hst) cudaEventRecord(he1[3], cs);
        const uint16_t* pc = reinterpret_cast<const uint16_t*>(w0->blob_ + w0->find("candidate_selector.predecessor_codebook").off);
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(w0->blob_ + w0->find("candidate_selector.successor_codebook").off);
        for (int i = 0; i < n; ++i) {
            Dflash2Drafter* d = ds[i];
            if (!d->wide_ || d->use_full_) continue;
            df2_topk_merge2(d->topscratch_, (const uint32_t*) (b.hs_h1 + 64 + 8 * b.xqb) + (size_t) (cpt ? i : d->wide_idx_) * b.partw, split, d->dvocab_, DF2_KD,
                            d->topval_, d->toptok_, cs);
#if __has_include("strata/core/geometry_selected.hpp")
            df2_select(b.hsel_of(i, d->rank_), d->topval_, d->toptok_, pc, sc, d->rank_, DF2_KD, b.d_tab + 32 * i + 16, d->out_tok_, d->out_prob_, cs);
#else
            df2_select(d->hsel_, d->topval_, d->toptok_, pc, sc, d->rank_, DF2_KD, d->d_meta_ + 16, d->out_tok_, d->out_prob_, cs);
#endif
        }
        if (hst) cudaEventRecord(he1[4], cs);
    } catch (const std::exception& e) {
        err = std::string("dflash2 batched head split: ") + e.what();
        return false;
    }
    return true;
}
#if __has_include("strata/core/geometry_selected.hpp")
bool Dflash2Drafter::draft_many(Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0,
                                const int32_t* anchor, int32_t* const* drafts, float* const* probs, std::string& err, int most) {
    const int kd = std::max(1, std::min(most, (int) kDrafts));
    // [claude 12-23] 9..16 drafters of one draft each in one round (2 rows each, one pass over the block's and the head's weights: the head takes 16
    // columns a pass); more drafts, whole-head rounds or STRATA_DF2_ROUND16=0: 8 at a time, as before
    static const bool r16 = [] { const char* e = std::getenv("STRATA_DF2_ROUND16"); return !(e && e[0] == '0'); }();
    static const bool r16_short = [] { const char* e = std::getenv("STRATA_DF2_BLOCK_SHORT"); return !(e && e[0] == '0'); }();
    if (n > 8 && !(r16 && r16_short && kd == 1 && n <= Batch::kBS)) {
        for (int i = 0; i < n; i += 8) {
            first_base = i;
            const bool ok = draft_many(ds + i, std::min(8, n - i), taps + i, n_new + i, pos0 + i, anchor + i, drafts + i, probs + i, err, most);
            first_base = 0;
            if (!ok) return false;
        }
        return true;
    }
#else
bool Dflash2Drafter::draft_many(Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0,
                                const int32_t* anchor, int32_t* const* drafts, float* const* probs, std::string& err) {
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    for (int q = 0; q < n; ++q) df2_slot_guard(ds[q] != nullptr && ds[q]->shared_, "draft_many");
#endif
    if (n <= 0) return true;
    if (n == 1 && !ds[0]->wide_) return ds[0]->draft(taps[0], n_new[0], pos0[0], anchor[0], drafts[0], probs[0], err);
    const OnDevice on_device(ds[0]->device_);
#if __has_include("strata/core/geometry_selected.hpp")
    ctx_many_wait();
#endif
    // [claude 12-15] STRATA_DF2_TIME=1 (measurement): the wait for the card's earlier work apart from the round itself
    static const bool tsplit = [] { const char* e = std::getenv("STRATA_DF2_TIME"); return e && e[0] == '1'; }();
    static double t_wait = 0, t_round = 0, t_host = 0, t_seg[4] = {}, t_pre = 0, t_stage = 0;
    static long t_n = 0, t_nb = 0, t_odd = 0, t_full = 0, t_eag = 0;
    static cudaEvent_t tev[5] = {}, tevs = nullptr;
    if (tsplit && !tevs) cudaEventCreate(&tevs);
    if (tsplit && !tev[0]) for (auto& e : tev) cudaEventCreate(&e);
    Clock::time_point tw0 = Clock::now();
    if (tsplit) cudaStreamSynchronize(ds[0]->cs_), cudaDeviceSynchronize();
    const double waited = tsplit ? ms_since(tw0) : 0.0;
#if __has_include("strata/core/geometry_selected.hpp")
    int t_kind = -1;   // (STRATA_DF2_TIME) the round's head path
#endif
    const Clock::time_point t0 = Clock::now();
    if (tsplit) cudaEventRecord(tevs, ds[0]->cs_);
    bool any_odd = false;   // [claude 12-15] a round the batched block does not cover (eager window, whole head, not a wide slot)
    for (int i = 0; i < n; ++i) {
        if (ds[i]->device_ != ds[0]->device_) { err = "dflash2: draft_many over two cards"; return false; }
        bool eager = false;
        if (!ds[i]->round_stage(taps[i], n_new[i], pos0[i], anchor[i], eager, err)) return false;
        any_odd = any_odd || !ds[i]->wide_;   // [claude 12-15] eager windows (meta[18]) and whole-head rounds are covered too
    }
    // one stream: the first drafter's.  Its own earlier work (a context() call) is on it; the others' streams are quiet (their
    // context() calls synchronize) - a round of drafter i waits for nothing else of theirs
    cudaStream_t cs = ds[0]->cs_;
#if __has_include("strata/core/geometry_selected.hpp")
    if (ds[0]->ring_ && !ds[0]->ring_flush(cs)) { err = "dflash2: the draft head ring's rows"; return false; }   // shared by the clones
#endif
    std::atomic_thread_fence(std::memory_order_seq_cst);
    static const bool batch_env = [] { const char* e = std::getenv("STRATA_DF2_BATCH"); return !(e && e[0] == '0'); }();
    static const bool mixed_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_MIXED"); return e == nullptr || e[0] != '0'; }();
    bool mixed_head = false, any_full = false;
    for (int i = 0; i < n; ++i) any_full = any_full || ds[i]->use_full_;
    Batch* bt = batch_env && !any_odd && n >= 2 ? batch_of(ds[0]->device_, false) : nullptr;
    int G = 0;
    for (int i = 0; bt != nullptr && i < n; ++i) G = std::max(G, ds[i]->wide_idx_ + 1);
#if __has_include("strata/core/geometry_selected.hpp")
    if (n > Batch::kBS || G > Batch::kMaxIdx) bt = nullptr;   // [claude 12-22] any index
#else
    if (G > 8) bt = nullptr;   // [claude 12-19] Codex review: slot[8] / sel[8] / blkm[256] hold 8 wide indices; a C9..C16 batch draining
                               // to <= 5 drafting streams can keep a slot >= 8 - the per-slot rounds below, not an out-of-bounds read
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    for (int i = 0; bt != nullptr && i < n; ++i)
        if (bt->slot[i] == nullptr) bt = nullptr;   // (the first n slots' scratch)
    const unsigned cmask = 1;   // always over the drafting slots only
#else
    for (int i = 0; bt != nullptr && i < G; ++i)
        if (bt->slot[i] == nullptr) bt = nullptr;
#if __has_include("strata/core/geometry_selected.hpp")
    static const bool compact_env = [] { const char* e = std::getenv("STRATA_DF2_COMPACT"); return !(e && e[0] == '0'); }();
#else
    static const bool compact_env = false;
#endif
    unsigned cmask = 0;   // [claude 12-18] the drafting set (0: the wide-index layout over 0 .. G-1)
    if (bt != nullptr && compact_env && n < G) {
        unsigned m = 0;
        for (int i = 0; i < n; ++i) m |= 1u << ds[i]->wide_idx_;
        if (__builtin_popcount(m) == n) cmask = m;
    }
#if __has_include("strata/core/geometry_selected.hpp")
    if (cmask == 0 && G > 8) bt = nullptr;   // (STRATA_DF2_COMPACT=0)
#endif
    if (bt != nullptr) {
        int j = 0;
#if __has_include("strata/core/geometry_selected.hpp")
        for (int w = 0; w < G; ++w)
#else
        for (int w = 0; w < 8; ++w)
#endif
            if (cmask == 0 ? w < G : ((cmask >> w) & 1u) != 0) bt->sel[j++] = w;
    }
#endif
    const int GB = cmask != 0 ? n : G;   // the block's groups
    if (bt != nullptr) {
#if __has_include("strata/core/geometry_selected.hpp")
        if (!batch_alloc(bt, err)) return false;
        auto* ring_tab = reinterpret_cast<unsigned long long*>(bt->h_tab + Batch::kMetaWords);
        // [claude 12-23] the block only as long as the drafts asked for: a mask row's draft hardly depends on the rows after it (C8, one draft:
        // 13.51 tokens a window over 2 rows, 13.66 over 8; d872)
        static const bool br_all = [] { const char* e = std::getenv("STRATA_DF2_BLOCK_SHORT"); return e && e[0] == '0'; }();
        const int br = bt->rows = br_all ? (int) kRows : std::min((int) kRows, (kd + 2) / 2 * 2);
        for (int i = 0; i < n; ++i) {   // (draft_many synchronizes at its end: the last round has read its table)
            std::memcpy(bt->h_tab + 32 * i, ds[i]->h_meta_, 32 * 4);
            for (int r = 0; r < br; ++r) {
                bt->h_tab[Batch::kRowWords + i * br + r] = ds[i]->h_meta_[8 + r];
                bt->h_tab[Batch::kRowWords + 64 + i * br + r] = ds[i]->h_meta_[24 + r];
            }
            for (int l = 0; l < ds[i]->L_ && l < 8; ++l) {
                ring_tab[2 * Batch::kBS * l + i] = (unsigned long long) (uintptr_t) ds[i]->kring_[l];
                ring_tab[2 * Batch::kBS * l + Batch::kBS + i] = (unsigned long long) (uintptr_t) ds[i]->vring_[l];
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
#else
        if (!bt->alloc_ok) {   // the batched rows' buffers, once (64 rows)
            Dflash2Drafter* c0 = bt->slot[0];
            const size_t RB = (size_t) 8 * kRows, N = c0->N_, I = c0->I_, A = (size_t) c0->NH_ * c0->HD_, KV = (size_t) c0->NKV_ * c0->HD_;
            const size_t W = std::max({N, I, A});
            auto dev = [&](auto** p, size_t cnt) {
                using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
                return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess && cudaMemset(*p, 0, cnt * sizeof(T)) == cudaSuccess;
            };
            const bool ok = dev(&bt->h, RB * N) && dev(&bt->xn, RB * N) && dev(&bt->fn, RB * N) && dev(&bt->dyn, RB * (size_t) c0->dyn_stride_) &&
                            dev(&bt->q, RB * A) && dev(&bt->qn, RB * A) && dev(&bt->k, RB * KV) && dev(&bt->v, RB * KV) && dev(&bt->kblk, RB * KV) &&
                            dev(&bt->o, RB * N) && dev(&bt->gate, RB * I) && dev(&bt->up, RB * I) && dev(&bt->mlp, RB * N) && dev(&bt->rt, RB * 128) &&
                            dev(&bt->xq, RB * W + 4096) && dev(&bt->xq2, RB * W + 4096) && dev(&bt->xd, RB * W / 32 + 64) && dev(&bt->xd2, RB * W / 32 + 64) &&
                            cudaStreamCreateWithFlags(&bt->cap, cudaStreamNonBlocking) == cudaSuccess;
            if (!ok) { err = "dflash2: the batched round's buffers do not fit"; return false; }
            bt->alloc_ok = true;
        }
#endif
        mixed_head = mixed_on && any_full && ds[0]->n_full_ > 0;
        if (tsplit) { cudaEventRecord(tev[0], cs); t_stage += ms_since(t0); }
#if __has_include("strata/core/geometry_selected.hpp")
        const bool ctx_done = batch_context(*bt, ds, n, taps, n_new, pos0, cs, err);
        if (!ctx_done && !err.empty()) return false;
        for (int i = 0; !ctx_done && i < n; ++i) {
#else
        for (int i = 0; i < n; ++i) {
#endif
            if (!ds[i]->capture_ctx(n_new[i], err)) return false;
            if (cudaGraphLaunch(ds[i]->ctx_exec_[n_new[i]], cs) != cudaSuccess) { err = std::string("dflash2 draft (ctx): ") + cudaGetErrorString(cudaGetLastError()); return false; }
        }
        if (tsplit) cudaEventRecord(tev[1], cs);
#if __has_include("strata/core/geometry_selected.hpp")
        cudaGraphExec_t& blk = bt->blk[n][br / 2];
        // [claude 12-28] a stress test of captures beside other threads: every STRATA_DF2_RECAPTURE'th round records its graph again (the old one is left, not freed)
        static const int again = [] { const char* e = std::getenv("STRATA_DF2_RECAPTURE"); return e ? std::atoi(e) : 0; }();
        if (static int rounds = 0; again > 0 && ++rounds % again == 0) blk = nullptr;
#else
        cudaGraphExec_t& blk = cmask != 0 ? bt->blkm[cmask] : bt->blk[G];
#endif
        if (!blk) {
#if __has_include("strata/core/geometry_selected.hpp")
          const Clock::time_point tcap0 = Clock::now();   // [claude 12-24] the capture's cost, in the line below
          for (int attempt = 0;; ++attempt) {   // [claude 12-19] an invalidated capture is cleared and taken again (capture_ctx)
#endif
            if (cudaStreamBeginCapture(bt->cap, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture (batched)"; return false; }
            
#if __has_include("strata/core/geometry_selected.hpp")
            const bool ok = record_block_batched(*bt, GB, bt->cap, err, br);
#else
            const bool ok = record_block_batched(*bt, GB, bt->cap, err);
#endif
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(bt->cap, &graph);
            if (!ok || ce != cudaSuccess || cudaGraphInstantiate(&blk, graph, 0) != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                if (err.empty()) err = std::string("dflash2: capture (batched): ") + cudaGetErrorString(ce);
#if __has_include("strata/core/geometry_selected.hpp")
                blk = nullptr;
                (void) cudaGetLastError();
                if (attempt + 1 < df2_capture_retries()) {
                    std::fprintf(stderr, "strata dflash2: a capture failed (%s) - capturing again (%d)\n", err.c_str(), attempt + 1);
                    err.clear();
                    continue;
                }
#endif
                return false;
            }
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
            { size_t nodes = 0;
              if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) { nodes = 0; (void) cudaGetLastError(); }
              bt->blk_nodes[n][br / 2] = nodes; }
#endif
            cudaGraphDestroy(graph);
#if __has_include("strata/core/geometry_selected.hpp")
            break;
          }
#endif
#if __has_include("strata/core/geometry_selected.hpp")
            { static double cap_ms = 0.0; const double c1 = ms_since(tcap0); cap_ms += c1;
              std::fprintf(stderr, "strata dflash2: captured the batched round over any %d slots, %d rows each (%.1f ms, %.1f ms of captures so far)\n", n, br, c1, cap_ms); }
#else
            if (cmask == 0) std::fprintf(stderr, "strata dflash2: captured the batched round over %d slots\n", G);
#endif
        }
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
        static const bool blk_own = [] { const char* e = std::getenv("STRATA_DF2_BLOCK_OWN"); return !(e && e[0] == '0'); }();   // 0: through HIP's graph launch, as before
        cudaError_t oe = cudaSuccess;
        bool own = false;
        if (blk_own && own_dispatch_enabled() && bt->blk_nodes[n][br / 2] > 0) {
            auto& o = bt->od[cs];
            if (!o) o = std::make_unique<OwnDispatch>(ds[0]->device_, cs);
            own = o->launch(blk, bt->blk_nodes[n][br / 2], oe, [](cudaGraphExec_t) { return true; });   // (the block's graphs live as long as the process)
            if (own && oe != cudaSuccess) { err = std::string("dflash2 draft (batched): ") + cudaGetErrorString(oe); return false; }
        }
        if (!own)
#endif
        if (cudaGraphLaunch(blk, cs) != cudaSuccess) { err = std::string("dflash2 draft (batched): ") + cudaGetErrorString(cudaGetLastError()); return false; }
        for (int i = 0; i < n; ++i) {
            if (ds[i]->round_window_ != ds[i]->window_) { ++ds[i]->eager_rounds; ds[i]->round_window_ = ds[i]->window_; }
#if !__has_include("strata/core/geometry_selected.hpp")
            if (ds[i]->use_full_ && !mixed_head && !ds[i]->full_head_tail(cs, err, true)) return false;   // whole-head rounds: their own head, top-k, selector
#endif
        }
        if (tsplit) cudaEventRecord(tev[2], cs);
    }
    // [claude 12-15] wide clones own their scratch: their rounds run on their own streams, side by side, joined back on cs
    cudaEvent_t ev0 = ds[0]->ev_fork_;
    bool forked = false;
    static const bool par = [] { const char* e = std::getenv("STRATA_DF2_PAR"); return e && e[0] == '1'; }();   // 12-15 A/B: one stream is as fast (C2 2.6 vs 4.0 ms)
    for (int i = 0; bt == nullptr && i < n; ++i) {
        if (par && ds[i]->wide_ && i > 0) {
            if (!forked) { cudaEventRecord(ev0, cs); forked = true; }
            cudaStreamWaitEvent(ds[i]->cs_, ev0, 0);
            if (!ds[i]->round_launch(ds[i]->cs_, n_new[i], err)) return false;
            cudaEventRecord(ds[i]->ev_join_, ds[i]->cs_);
        } else if (!ds[i]->round_launch(cs, n_new[i], err)) return false;
    }
    for (int i = 1; bt == nullptr && i < n; ++i)
        if (par && ds[i]->wide_) cudaStreamWaitEvent(cs, ds[i]->ev_join_, 0);
    // [claude 12-15] the wide head over slots 0 .. the highest wide one (a slot not drafting now gets logits it never reads), then
    // each wide round's top-k + selector
    int gmax = -1;
    const Dflash2Drafter* w0 = nullptr;
    for (int i = 0; i < n; ++i)
        if (ds[i]->wide_ && !ds[i]->use_full_) { gmax = std::max(gmax, ds[i]->wide_idx_); w0 = ds[i]; }
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-22] the same, over the drafting slots only (cmask): group j = ds[j]; the logits go to the areas
    // of slots 0 .. n-1 (every slot's area is scratch between rounds), the picks to each slot's own buffers
    auto compact_head = [&]() -> bool {   // false + empty err: not applicable
        const Dflash2Drafter* f0 = ds[0];
        float* lg = (float*) ((uint8_t*) f0->logits_ - (int64_t) f0->wide_idx_ * (int64_t) f0->wide_stride_);
        unsigned fm = 0;
        for (int i = 0; i < n; ++i) {
            if (ds[i]->use_full_) fm |= 1u << i;
        }
        const int64_t rows = fm != 0 ? f0->n_full_ : f0->n_dvocab_;
        if (!kernels::df2_head_wide_mixed_t(f0->head_type_, f0->head_w_, bt->gx_of(0), (int64_t) ((size_t) bt->rows * bt->rowb), lg, (int64_t) f0->wide_stride_, f0->n_dvocab_, (int) rows, f0->N_, n, kd,
                                          fm, f0->n_full_, (int) f0->n_dvocab_, cs)) return false;
        if (tsplit) { cudaEventRecord(tev[3], cs); t_kind = fm != 0 ? 1 : 2; }   // [claude 12-23] (was not stamped: the head's time came out negative)
        try {
            kernels::Df2PickSlots z{};
            for (int i = 0; i < n; ++i) {
                Dflash2Drafter* d = ds[i];
                z.logits[i] = (const float*) ((const uint8_t*) lg + (size_t) i * f0->wide_stride_);
                z.n[i] = d->use_full_ ? (int) d->n_full_ : (int) d->n_dvocab_;
                z.scratch[i] = d->topscratch_; z.val[i] = d->topval_; z.tok[i] = d->toptok_;
                z.hp[i] = bt->hsel_of(i, d->rank_); z.anchor[i] = bt->d_tab + 32 * i + 16; z.out_tok[i] = d->out_tok_; z.out_prob[i] = d->out_prob_;
            }
            z.idx_map = f0->dvocab_; z.rank = f0->rank_; z.rows = kd;   // (the clones share the parent's vocabulary map and codebooks)
            z.pred_cb = reinterpret_cast<const uint16_t*>(f0->blob_ + f0->find("candidate_selector.predecessor_codebook").off);
            z.succ_cb = reinterpret_cast<const uint16_t*>(f0->blob_ + f0->find("candidate_selector.successor_codebook").off);
            const int32_t* given = nullptr;
            if (!first_list(n, z.first, z.first_below, given, err)) return false;
            if (given != nullptr) {
                struct Arg { int n; int32_t* f; } a{n, const_cast<int32_t*>(given)};
                kernels::df2_pick_slots(z, n, cs, [](void* p) { auto* q = static_cast<Arg*>(p); first_drafts(first_base, q->n, q->f); std::atomic_thread_fence(std::memory_order_seq_cst); }, &a);
            } else kernels::df2_pick_slots(z, n, cs);
        } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    };
    auto to_slots = [&]() -> bool {   // a head path that reads the slots' own buffers: what the block left by position goes there
        const size_t rowb = (size_t) (bt->rows - 1) * bt->rowb;
        for (int i = 0; i < n; ++i)
            if (cudaMemcpyAsync(ds[i]->xq_, bt->gx_of(i), rowb, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(ds[i]->d_meta_, bt->d_tab + 32 * i, 32 * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(ds[i]->hsel_, bt->hsel_of(i, ds[i]->rank_), (size_t) (bt->rows - 1) * ds[i]->rank_ * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "dflash2: the batched rows' copy to their slots";
                return false;
            }
        return true;
    };
    // [claude 12-23] few columns: the whole head on this card is one pass over its weights, as quick as its two halves on two cards with their
    // hand-over (8 slots, one draft: 0.67 + 0.35 ms with the picks a slot at a time, split 0.76; d870)
    // [claude 12-25] ... unless the other card is free behind its own drafts and its half costs no launch a slot (peer_queue)
    if (bt != nullptr && (any_full || (n * kd <= 16 && (peer_queue == nullptr || bt->hs_state < 0)))) {
        if (mixed_on && compact_head()) { mixed_head = false; w0 = nullptr; }
        else {
            if (!err.empty() || !to_slots()) return false;
            for (int i = 0; i < n; ++i)
                if (ds[i]->use_full_ && !ds[i]->full_head_tail(cs, err, true)) return false;
            mixed_head = false;
        }
    }
#endif
    // [claude 12-15] batched rounds with whole-head slots: one WMMA pass over the whole head for every slot (the whole-head groups write
    // every row at their pitch, the others their prefix) instead of a separate whole-head read per such slot
    if (mixed_head) {
        unsigned fm = 0;
        int gm = -1;
        const Dflash2Drafter* f0 = nullptr;
        for (int i = 0; i < n; ++i) {
            gm = std::max(gm, ds[i]->wide_idx_);
            if (ds[i]->use_full_) fm |= 1u << ds[i]->wide_idx_;
            if (f0 == nullptr || ds[i]->wide_idx_ < f0->wide_idx_) f0 = ds[i];
        }
        const int64_t back = (int64_t) f0->wide_idx_ * (int64_t) f0->wide_stride_;
        if (!kernels::df2_head_wide_mixed_t(f0->head_type_, f0->head_w_, (const uint8_t*) f0->xq_ - back, (int64_t) f0->wide_stride_, (float*) ((uint8_t*) f0->logits_ - back),
                                          (int64_t) f0->wide_stride_, f0->n_dvocab_, (int) f0->n_full_, f0->N_, gm + 1, kDrafts, fm, f0->n_full_,
                                          (int) f0->n_dvocab_, cs)) {   // another card: each whole-head slot its own head read
            for (int i = 0; i < n; ++i)
                if (ds[i]->use_full_ && !ds[i]->full_head_tail(cs, err, true)) return false;
            mixed_head = false;
        }
        for (int i = 0; mixed_head && i < n; ++i)
            if (ds[i]->use_full_ && !ds[i]->full_head_tail(cs, err, false)) return false;   // top-k + selector over the whole head
        if (mixed_head && tsplit && bt != nullptr) cudaEventRecord(tev[3], cs);
        for (int i = 0; mixed_head && i < n; ++i)
            if (ds[i]->wide_ && !ds[i]->use_full_ && cudaGraphLaunch(ds[i]->exec_post_, cs) != cudaSuccess) {
                err = std::string("dflash2 draft (post): ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        if (mixed_head) w0 = nullptr;
    }
    // [claude 12-17] default on (STRATA_BATCH_DF2_HSPLIT=0: off): C4 256K cap drafting 2.65 -> 2.47 ms/window, window 12.82 -> 12.63, replies 4/4
    static const bool bhs_env = [] { const char* e = std::getenv("STRATA_BATCH_DF2_HSPLIT"); return !(e && e[0] == '0'); }();
    if (w0 != nullptr && bhs_env && bt != nullptr) {
        std::string e2;
        if (batch_head_split(*bt, ds, n, w0, cmask != 0 ? -1 - n : gmax, cs, e2 DF2_KD_ARG)) {   // [claude 12-18] < 0: compact (n groups, ds order)   // done: head, top-k and selector of every wide slot
            w0 = nullptr;
            if (tsplit) cudaEventRecord(tev[3], cs);   // (STRATA_DF2_TIME: the head stage's end, as the one-card path records it)
#if __has_include("strata/core/geometry_selected.hpp")
            t_kind = 0;
#endif
        }
        else if (!e2.empty()) { err = e2; return false; }                     // (false + no error: not applicable, the one-card head below)
    }
#if __has_include("strata/core/geometry_selected.hpp")
    if (w0 != nullptr && bt != nullptr && cmask != 0 && !any_full) {   // the one-card head, the drafting slots only
        if (compact_head()) w0 = nullptr;
        else if (!err.empty() || !to_slots()) return false;
    }
#endif
    if (w0 != nullptr) {
        const int64_t back = (int64_t) w0->wide_idx_ * (int64_t) w0->wide_stride_;
        try {
            DF2_HEAD_WIDE(w0->head_type_, w0->head_w_, (const uint8_t*) w0->xq_ - back, (int64_t) w0->wide_stride_, (float*) ((uint8_t*) w0->logits_ - back),
                                   (int64_t) w0->wide_stride_, w0->n_dvocab_, (int) w0->n_dvocab_, w0->N_, gmax + 1, kDrafts, cs);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (tsplit && bt != nullptr) cudaEventRecord(tev[3], cs);
        for (int i = 0; i < n; ++i)
            if (ds[i]->wide_ && !ds[i]->use_full_ && cudaGraphLaunch(ds[i]->exec_post_, cs) != cudaSuccess) {
                err = std::string("dflash2 draft (post): ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
    }
    if (tsplit && bt != nullptr) cudaEventRecord(tev[4], cs);
    // [claude 12-15] STRATA_DF2_BATCH_CHECK=1 (debug): slot ds[0]'s rows of the batched block vs its own round graph (run after it)
    static int chk_left = [] { const char* e = std::getenv("STRATA_DF2_BATCH_CHECK"); return e ? std::atoi(e) : 0; }();
    for (int ci = 0; bt != nullptr && chk_left > 0 && ci < n && bt->rows == kRows; ++ci) if (!ds[ci]->use_full_ && ds[ci]->round_window_ == ds[ci]->window_ && h_meta_ok(ds[ci])) {
        if (ci == n - 1) --chk_left;
        Dflash2Drafter* c = ds[ci];
#if __has_include("strata/core/geometry_selected.hpp")
        const int N = c->N_, R = kRows, i = ci;   // (by position)
        if (!c->exec_[n_new[ci]] && !c->capture(n_new[ci], c->graph_taps_, err)) return false;
#else
        const int N = c->N_, R = kRows, i = c->wide_idx_;
#endif
        std::vector<float> a((size_t) R * N), b2((size_t) R * N), ha((size_t) kDrafts * c->rank_), hb((size_t) kDrafts * c->rank_);
        cudaStreamSynchronize(cs);
        cudaMemcpy(a.data(), bt->fn + (size_t) i * R * N, a.size() * 4, cudaMemcpyDeviceToHost);
#if __has_include("strata/core/geometry_selected.hpp")
        cudaMemcpy(ha.data(), bt->hsel_of(ci, c->rank_), ha.size() * 4, cudaMemcpyDeviceToHost);
#else
        cudaMemcpy(ha.data(), c->hsel_, ha.size() * 4, cudaMemcpyDeviceToHost);
#endif
        if (cudaGraphLaunch(c->exec_[n_new[ci]], cs) == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess) {
            cudaMemcpy(b2.data(), c->fn_, b2.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), c->hsel_, hb.size() * 4, cudaMemcpyDeviceToHost);
            for (int r = 0; r < R; r += 7) {
                double md = 0, mx = 0;
                for (int k = 0; k < N; ++k) { md = std::max(md, (double) std::fabs(a[(size_t) r * N + k] - b2[(size_t) r * N + k])); mx = std::max(mx, (double) std::fabs(b2[(size_t) r * N + k])); }
                std::fprintf(stderr, "strata df2 batch check: slot %d of G %d, n_new %d, fn row %d maxdiff %.3g of %.3g (batched[0..2] %.4g %.4g %.4g own %.4g %.4g %.4g)\n", i, G, n_new[ci], r, md, mx,
                             a[(size_t) r * N], a[(size_t) r * N + 1], a[(size_t) r * N + 2], b2[(size_t) r * N], b2[(size_t) r * N + 1], b2[(size_t) r * N + 2]);
            }
            {   // last layer's intermediates (own graph unfused: STRATA_DF2_FUSE=0)
                const int A = c->NH_ * c->HD_, KV = c->NKV_ * c->HD_, ds = c->dyn_stride_;
                struct Bf { const char* nm; const float* a; const float* b; size_t n; } bf[] = {
                    {"dyn", bt->dyn + (size_t) i * R * ds, c->dyn_, (size_t) R * ds}, {"q", bt->q + (size_t) i * R * A, c->q_, (size_t) R * A},
                    {"k", bt->k + (size_t) i * R * KV, c->k_, (size_t) R * KV}, {"v", bt->v + (size_t) i * R * KV, c->v_, (size_t) R * KV},
                    {"qn", bt->qn + (size_t) i * R * A, c->qn_, (size_t) R * A}, {"kblk", bt->kblk + (size_t) i * R * KV, c->kblk_, (size_t) R * KV},
                    {"o", bt->o + (size_t) i * R * N, c->o_, (size_t) R * N}, {"gate", bt->gate + (size_t) i * R * c->I_, c->gate_, (size_t) R * c->I_},
                    {"mlp", bt->mlp + (size_t) i * R * N, c->mlp_, (size_t) R * N}, {"h", bt->h + (size_t) i * R * N, c->h_, (size_t) R * N}};
                for (const Bf& f : bf) {
                    std::vector<float> x(f.n), y(f.n);
                    cudaMemcpy(x.data(), f.a, f.n * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(y.data(), f.b, f.n * 4, cudaMemcpyDeviceToHost);
                    double d = 0, m = 0; size_t at = 0;
                    for (size_t k = 0; k < f.n; ++k) { const double e = std::fabs(x[k] - y[k]); if (e > d) { d = e; at = k; } m = std::max(m, (double) std::fabs(y[k])); }
                    std::fprintf(stderr, "strata df2 batch check:   %s maxdiff %.3g of %.3g at %zu\n", f.nm, d, m, at);
                }
            }
            double md = 0;
            for (size_t k = 0; k < ha.size(); ++k) md = std::max(md, (double) std::fabs(ha[k] - hb[k]));
            std::fprintf(stderr, "strata df2 batch check: hsel maxdiff %.3g\n", md);
        }
    }
    const double host_ms = ms_since(t0);
    if (cudaStreamSynchronize(cs) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    const double ms = ms_since(t0);
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-25] the split head's flags, as draft() reads them: where a card waited 100 ms in vain the picks may come from an older round's rows.
    // The round's drafts are dropped, and the other card's queue ends before the next round clears the flags
    bool drop = false;
    if (bt != nullptr && bt->hs_ran != nullptr) {
        const volatile uint32_t* hf = (const volatile uint32_t*) bt->hs_host;
        static const long fail_at = [] { const char* e = std::getenv("STRATA_DF2_HS_FAIL_AT"); return e ? std::atol(e) : -1L; }();   // (tests)
        static long split_rounds = 0;
        drop = hf[2] != 0u || hf[3] != 0u || (fail_at >= 0 && split_rounds++ == fail_at);
        bt->hs_late = drop ? bt->hs_late + 1 : 0;
        if (drop) {
            std::fprintf(stderr, "strata dflash2: the batched head split timed out (CUDA%d waited %u, CUDA%d %u): the round's drafts are dropped (%d in a row)%s\n",
                         ds[0]->device_, hf[2], bt->hs_dev, hf[3], bt->hs_late, bt->hs_late >= 3 ? "; the head runs on one card from now on" : "");
            { const OnDevice on(bt->hs_dev); if (cudaStreamSynchronize((cudaStream_t) bt->hs_ran) != cudaSuccess) { err = std::string("dflash2 head split: ") + cudaGetErrorString(cudaGetLastError()); return false; } }
            if (bt->hs_late >= 3) bt->hs_state = -1;
        }
        bt->hs_ran = nullptr;
    }
    // [claude 12-23] STRATA_DF2_TIME=1: the round's stages by drafting slots and by head path (0 split over both cards, 1 whole head in one
    // pass, 2 short head on one card, 3 not batched: a round a slot), GPU ms from the stamps
    if (tsplit) {
        struct Row { long c = 0; double wait = 0, round = 0, seg[4] = {}; long rows = 0; };
        static Row tab[4][33];
        static long calls = 0;
        Row& r = tab[bt == nullptr ? 3 : t_kind < 0 ? 2 : t_kind][std::min(n, 32)];
        ++r.c; r.wait += waited; r.round += ms;
        for (int i = 0; i < n; ++i) r.rows += n_new[i];
        if (bt != nullptr) for (int k = 0; k < 4; ++k) { float e = 0; if (cudaEventElapsedTime(&e, tev[k], tev[k + 1]) == cudaSuccess) r.seg[k] += e; }
        (void) cudaGetLastError();
        if (++calls % 200 == 0)
            for (int k = 0; k < 4; ++k)
                for (int q = 0; q <= 32; ++q)
                    if (tab[k][q].c >= 5) {
                        const Row& x = tab[k][q]; const double c = (double) x.c;
                        std::fprintf(stderr, "strata dflash2 rounds: %s, %d slots: %ld rounds, wait %.3f, round %.3f ms = ctx %.3f (%.1f rows) + block %.3f + head %.3f + top-k/select %.3f\n",
                                     k == 0 ? "head split" : k == 1 ? "whole head" : k == 2 ? "one-card head" : "a round a slot", q, x.c, x.wait / c, x.round / c, x.seg[0] / c,
                                     (double) x.rows / c, x.seg[1] / c, x.seg[2] / c, x.seg[3] / c);
                    }
    }
#endif
    if (tsplit) {
        t_wait += waited; t_round += ms; t_host += host_ms;
        if (bt != nullptr) for (int k = 0; k < 4; ++k) { float e = 0; cudaEventElapsedTime(&e, tev[k], tev[k + 1]); t_seg[k] += e; }
        if (bt != nullptr) { float e = 0; cudaEventElapsedTime(&e, tevs, tev[0]); t_pre += e; ++t_nb; }
        if (any_odd) ++t_odd;
        for (int i = 0; i < n; ++i) { t_full += ds[i]->use_full_; t_eag += !ds[i]->wide_; }
        if (++t_n % 200 == 0)
            std::fprintf(stderr, "strata dflash2 draft_many: %ld calls, avg wait before %.3f ms, round %.3f ms (host enqueue %.3f), %d slots last; batched %ld (odd %ld: slots whole-head %ld, not wide %ld) GPU: pre %.3f (host staging %.3f) ctx %.3f block %.3f head %.3f post %.3f\n", t_n,
                         t_wait / t_n, t_round / t_n, t_host / t_n, n, t_nb, t_odd, t_full, t_eag, t_pre / t_n, t_stage / t_n, t_seg[0] / t_n, t_seg[1] / t_n, t_seg[2] / t_n, t_seg[3] / t_n);
    }
    for (int i = 0; i < n; ++i) {
        ds[i]->round_finish(n_new[i], pos0[i], drafts[i], probs[i]);
#if __has_include("strata/core/geometry_selected.hpp")
        for (int k = drop ? 0 : kd; k < kDrafts; ++k) { drafts[i][k] = -1; if (probs[i]) probs[i][k] = 0.0f; }
#endif
        ds[i]->ms_draft += ms / n;
    }
    return true;
}
}  // namespace strata::core
#endif
