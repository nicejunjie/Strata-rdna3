// src/core/mtp_batch.cpp - the batched MTP drafter (include/strata/core/mtp_batch.hpp).
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/core/mtp_batch.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/core/bounded_wait.hpp"
#include "strata/core/mixer_guard.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/own_dispatch.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/mtp_batch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::core {
namespace {
constexpr float EPS = 1e-6f;
struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> void take(T*& p, uint64_t n) {
        p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
    }
};
bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}
const char* const kTiled[6] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                               "self_attn.v_proj.weight", "self_attn.o_proj.weight"};
}  // namespace

MtpBatch::~MtpBatch() { release(); }

void MtpBatch::release() {
    if (stuck_) return;   // its kernels still hold all of it, and a wait for them would not end: the process does
    if (cs_) cudaStreamSynchronize(cs_);
    delete od_;
    od_ = nullptr;
    for (auto& e : execs_) cudaGraphExecDestroy(e.second);
    execs_.clear();
    for (auto*& t : tiles_) { if (t) cudaFree(t); t = nullptr; }
    if (arena_) cudaFree(arena_);
    if (ring_) cudaFree(ring_);
    arena_ = ring_ = nullptr;
    if (h_in_) cudaFreeHost(h_in_);
    if (h_out_) cudaFreeHost(h_out_);
    if (h_prob_) cudaFreeHost(h_prob_);
    h_in_ = h_out_ = nullptr;
    h_prob_ = nullptr;
    if (cs_ && own_stream_) cudaStreamDestroy(cs_);
    cs_ = nullptr;
    (void) cudaGetLastError();
    ready_ = false;
    vram_ = 0;
}

bool MtpBatch::init(MtpDrafter& d, int slots, int window, std::string& err) {
    using namespace strata::kernels;
    d_ = &d;
    device_ = d.device_;
    slots_ = slots;
    W_ = std::max(128, window / 128 * 128);
    const ModelGeometry& g = *d.g_;
    const uint64_t T = kRows, S = kSlots, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim,
                   NKV = (uint64_t) g.n_head_kv, K = (uint64_t) d.ss_->k, FF = (uint64_t) g.n_ff, NE = (uint64_t) g.n_expert;
    auto fail = [&](const std::string& why) { err = "mtp batch: " + why; release(); return false; };
    if (slots < 1 || slots > kSlots) return fail("1..16 slots");
    if (HD != 256 || NH != NKV * 8 || HC != 4 || S * NH > (uint64_t) (kDSlot - kPosQ) || T * NKV > (uint64_t) (kPosQ - kPosK)) return fail("the layer's shape");
    if (!d.native_experts_ || S * K > 128) return fail("the pack's experts are not a GGUF type");
    if (d.dhead_ == nullptr || d.dvocab_ == nullptr) return fail("no draft head subset");
    if (d.hc_r8_[0] == nullptr) return fail("needs the int8 hyper-connection images (STRATA_MTP_GR_R8=1)");
    if (native_embed() == nullptr) return fail("needs the GGUF embedding table");
    own_stream_ = true;
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) return fail("stream");
    for (int i = 0; i < 6; ++i) {
        const MtpDrafter::Tensor* t = nullptr;
        for (const auto& x : d.tensors_) if (x.name == kTiled[i] && x.kind == "q8_0") t = &x;
        if (t == nullptr || t->rows % 16 != 0 || t->cols % 512 != 0) return fail(std::string(kTiled[i]) + " is not a Q8_0 matrix of 512-column groups");
        const uint64_t n = (uint64_t) t->rows * (uint64_t) t->cols, bytes = n + n / 32 * 2;
        if (cudaMalloc((void**) &tiles_[i], bytes) != cudaSuccess) return fail("the tiled projections do not fit");
        vram_ += bytes;
        df2_q8_tile(d.dense_ + t->off, tiles_[i], tiles_[i] + n, (int) t->cols, (int64_t) (n / 32), cs_);
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) return fail("tiling");
    if (!mapped(kInts * 4, (void**) &h_in_, (void**) &m_in_) || !mapped(S * 4, (void**) &h_out_, (void**) &m_out_) || !mapped(S * 4, (void**) &h_prob_, (void**) &m_prob_))
        return fail("mapped staging");
    auto carve = [&](Bump& b) {
        b.take(in_, kInts);
        b.take(Rin_, T * HC * N); b.take(R_, T * HC * N); b.take(emb_, T * N); b.take(e2_, T * N); b.take(hn_, T * HC * N); b.take(h2_, T * HC * N);
        b.take(mixed_, T * N); b.take(inj_, T * HC); b.take(inj2_, T * HC); b.take(lo_, T * (uint64_t) g.hc_lr); b.take(rs_, T * HC); b.take(bo_, S * N);
        b.take(xn_, T * HC * N); b.take(xd_, T * HC * N / 32); b.take(xi_, T * HC * N); b.take(k_, T * NKV * HD); b.take(v_, T * NKV * HD);
        b.take(qf_, S * NH * 2 * HD); b.take(q_, S * NH * HD); b.take(part_, mtp_ring_part_floats((int) S, (int) NKV, W_)); b.take(attn_, S * NH * HD);
        b.take(gated_, S * NH * HD); b.take(rl_, S * NE); b.take(w_, S * K); b.take(shared_, S * N); b.take(parts_, S * K * N); b.take(y_, S * N);
        b.take(sample_, S * N); b.take(sg_, S * FF); b.take(su_, S * FF); b.take(sgate_, S); b.take(logits_, S * (uint64_t) d.n_dvocab_); b.take(prob_, S + 4);
        b.take(dinj_, T * HC); b.take(xq_, native_q8_1_bytes((int) N, (int) T)); b.take(sq_, native_q8_1_bytes((int) std::max(N, FF), (int) S));
        b.take(esc_, native_expert_scratch_bytes((int64_t) (S * K), g.n_ff)); b.take(asc_, argmax_rows_scratch_bytes((int) S)); b.take(qcnt_, N / 32 + 16);
        b.take(ids_, S * K); b.take(edst_, S * K); b.take(etok_, S * K); b.take(gstart_, S * K + 1); b.take(gcnt_, 4); b.take(oid_, S + 4); b.take(gptr_, S * K);
    };
    Bump count;
    carve(count);
    const uint64_t rb = (uint64_t) slots * mtp_ring_bytes((int) NKV, W_);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess || cudaMalloc(&ring_, rb) != cudaSuccess) return fail("the buffers do not fit");
    cudaMemset(arena_, 0, count.used);
    cudaMemset(ring_, 0, rb);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used + rb;
    cudaDeviceSynchronize();
    // a draft head that is the vocabulary's first rows in order: read in steps (head_rows)
    static const bool steps_on = [] { const char* e = std::getenv("STRATA_BATCH_MTP_STEPS"); return !(e && e[0] == '0'); }();
    if (const char* e = std::getenv("STRATA_BATCH_MTP_STEP_COST"); e != nullptr && *e) step_cost_ = (float) std::atof(e);   // (tests)
    bool prefix = steps_on;
    for (size_t i = 0; prefix && i < d.dvocab_host_.size(); ++i) prefix = d.dvocab_host_[i] == (int32_t) i;
    special_ = Dflash2Drafter::kSpecialFrom;
    n_step_ = 0;
    if (prefix)
        for (int r : {65536, 131072, (int) d.n_dvocab_})
            if (r <= (int) d.n_dvocab_ && (n_step_ == 0 || r > step_[n_step_ - 1])) step_[n_step_++] = r;
    ready_ = true;
    std::fprintf(stderr, "strata mtp batch: %d slots, rings of %d cells, %.0f MiB (rings %.0f)\n", slots, W_, (double) vram_ / 1048576.0, (double) rb / 1048576.0);
    return true;
}

bool MtpBatch::record(int T, int S, int nv, const float* hidden, std::string& err) {
    using namespace strata::kernels;
    MtpDrafter& d = *d_;
    const ModelGeometry& g = *d.g_;
    const int N = (int) g.n_embd, HC = (int) g.hc, NH = (int) g.n_head, HD = (int) g.head_dim, NKV = (int) g.n_head_kv, K = (int) d.ss_->k, NE = (int) g.n_expert;
    const cudaStream_t cs = cs_;
    auto gemm = [&](const Df2Mat* m, int n, int n_in, int cols) {
        if (!df2_gemm_wide(m, n, xi_, xd_, n_in, cols, cs)) throw std::runtime_error("the wide multiply does not run on this card");
    };
    // one hyper-connection read (w: the drafter's names; r8: its int8 images); bo / inj: the write folded in
    auto mix = [&](const char* name, int r8, int n, const float* bo, const float* inj, float* inj_out, float* mixed) {
        const std::string b = name;
        FusedGrArgs fa[kRows];
        for (int t = 0; t < n; ++t) {
            FusedGrArgs& f = fa[t];
            f.R = f.R_out = R_ + (size_t) t * HC * N;
            f.apply = bo != nullptr;
            if (bo) { f.bo_prev = bo + (size_t) t * N; f.inj_prev = inj + (size_t) t * HC; }
            f.w_norm = d.f32((b + ".hc_norm.weight").c_str());
            f.w_down = d.bf16((b + ".input_mix_weight_down.weight").c_str());
            f.w_up = d.bf16((b + ".input_mix_weight_up.weight").c_str());
            f.w_inject = inj_out ? d.bf16((b + ".block_inject_weight.weight").c_str()) : nullptr;
            f.r8_down = (const int8_t*) d.hc_r8_[r8]; f.r8_up = (const int8_t*) d.hc_r8_[r8 + 1];
            f.eps = EPS; f.lo = lo_ + (size_t) t * g.hc_lr; f.rs = rs_ + (size_t) t * HC;
            f.inject_out = (inj_out ? inj_out : dinj_) + (size_t) t * HC; f.mixed = mixed + (size_t) t * N;
            f.q8_cnt = qcnt_; f.q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
        }
        if (!fused_gr_read_multi(fa, n, xn_, cs)) native_quantize_q8_1(mixed, xq_, N, n, cs);
    };
    try {
        copy_i32_from_mapped(in_, m_in_, kInts, cs);
        // ---- the input: hidden(i) + embedding(token i + 1)
        gather_rows((const uint8_t*) hidden, (int64_t) HC * N * 4, in_ + kSrc, T, (uint8_t*) Rin_, cs);
        native_embed()->gather_dev(in_ + kTok, T, emb_, cs);
        df2_rms_quant(emb_, d.f32("pre_fc_norm_embedding.weight"), nullptr, T, N, EPS, xi_, xd_, cs);
        { const Df2Mat m{tiles_[0], e2_, N}; gemm(&m, 1, N, T); }
        if (d.hnorm_stream_) native_qsa_rms_norm_grouped(Rin_, d.f32("pre_fc_norm_hidden.weight"), hn_, N, HC, T * HC, EPS, cs);
        else native_qsa_rms_norm_weighted(Rin_, d.f32("pre_fc_norm_hidden.weight"), hn_, HC * N, T, EPS, cs);
        df2_quant_rows(hn_, N, T * HC, xi_, xd_, cs);
        for (int c = 0; c < T * HC; c += 64) {
            const Df2Mat m{tiles_[1], h2_ + (size_t) c * N, N};
            if (!df2_gemm_wide(&m, 1, xi_ + (size_t) c * N, xd_ + (size_t) c * (N / 32), N, std::min(64, T * HC - c), cs)) throw std::runtime_error("the wide multiply does not run on this card");
        }
        add_streams_broadcast(h2_, e2_, R_, N, HC, T, cs);
        // ---- attention
        mix("attn_hyper_connection", 0, T, nullptr, nullptr, inj_, mixed_);
        df2_quant_rows(mixed_, N, T, xi_, xd_, cs);
        { const Df2Mat m[2] = {{tiles_[3], k_, NKV * HD}, {tiles_[4], v_, NKV * HD}}; gemm(m, 2, N, T); }
        native_qsa_rms_norm_rope(k_, HD, d.f32("self_attn.k_norm.weight"), k_, T * NKV, HD, 64, EPS, rope_scaling(), in_ + kPosK, cs);
        mtp_ring_append(k_, v_, in_ + kSlot, in_ + kCell, ring_, T, NKV, W_, cs);
        if (S == 0) return true;
        { const Df2Mat m{tiles_[2], qf_, NH * 2 * HD}; gemm(&m, 1, N, S); }
        native_qsa_rms_norm_rope(qf_, 2 * HD, d.f32("self_attn.q_norm.weight"), q_, S * NH, HD, 64, EPS, rope_scaling(), in_ + kPosQ, cs);
        mtp_ring_attention(q_, ring_, in_ + kDSlot, in_ + kDLast, in_ + kDFirst, part_, attn_, S, NKV, W_, cs);
        native_qsa_gate_apply(attn_, qf_, gated_, S * NH, HD, cs);
        df2_quant_rows(gated_, NH * HD, S, xi_, xd_, cs);
        { const Df2Mat m{tiles_[5], bo_, N}; gemm(&m, 1, NH * HD, S); }
        // ---- experts
        mix("mlp_hyper_connection", 2, S, bo_, inj_, inj2_, mixed_);
        NativeSharedWeights nsw;
        nsw.gate_data = d.wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = d.wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = d.wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = sq_;
        shared_expert_multi(S, mixed_, nullptr, nsw, d.bf16("mlp.shared_expert_gate.weight"), sg_, su_, sgate_, shared_, N, g.n_ff, cs, xq_, 0);
        bf16_gemv_fp32_mmvf_multi(mixed_, N, d.bf16("mlp.gate.weight"), rl_, NE, N, NE, S, cs);
        if (native_router_topk_supported(NE, K)) native_router_topk(rl_, ids_, w_, NE, K, S, cs);
        else router_top10(rl_, S, NE, K, ids_, w_, cs);
        moe_group_resident(ids_, S * K, K, d.experts_, (int64_t) d.expert_layout_.bytes, gptr_, gstart_, gcnt_, edst_, etok_, cs);
        native_expert_grouped(d.expert_layout_, gptr_, gstart_, gcnt_, edst_, etok_, S * K, S * K, xq_, esc_, parts_, cs);
        native_moe_combine_multi(parts_, w_, shared_, y_, N, K, S, cs);
        // ---- the head
        mix("hyper_connection_mixer", 4, S, y_, inj2_, nullptr, sample_);
        if (df2_head_wide_takes(d.dhead_type_))
            df2_head_wide_t(d.dhead_type_, d.dhead_, xq_, (int64_t) (N / 32) * 36, logits_, (int64_t) nv * 4, nv, nv, N, S, 1, cs);
        else
            for (int c = 0; c < S; c += 8)
                native_mmvq(d.dhead_type_, d.dhead_, xq_ + (size_t) c * (N / 32) * 36, logits_ + (size_t) c * nv, N, nv, std::min(8, S - c), cs);
        if (!q4_argmax_prob_nf(logits_, S, nv, asc_, oid_, prob_, cs)) {
            argmax_rows(logits_, S, nv, asc_, oid_, cs);
            row_top_prob(logits_, S, nv, oid_, prob_, cs);
        }
        map_ids(oid_, d.dvocab_, S, cs);
        mtp_publish(oid_, prob_, S, m_out_, m_prob_, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp batch: ") + e.what();
        return false;
    }
    return true;
}

int MtpBatch::head_rows(const Row* rows, int T, int S) {
    if (n_step_ < 2) return (int) d_->n_dvocab_;
    for (int t = 0; t < T; ++t) {
        const int32_t w = rows[t].token;
        if (w >= special_) continue;
        for (int k = 0; k < n_step_; ++k) far_[rows[t].slot][(size_t) k] += ((w >= step_[k] ? 1.0f : 0.0f) - far_[rows[t].slot][(size_t) k]) / 32.0f;
    }
    // words gained a stream by reading on to step k, against what the reading costs (step_cost_ of a window's words for 64K rows)
    int best = 0;
    float most = 0.0f;
    for (int k = 1; S > 0 && k < n_step_; ++k) {
        float g = 0.0f;
        for (int i = 0; i < S; ++i) g += far_[rows[i].slot][0] - far_[rows[i].slot][(size_t) k];
        g = g / (float) S - step_cost_ * (float) (step_[k] - step_[0]) / 65536.0f;
        if (g > most) { most = g; best = k; }
    }
    if (S > 0) ++rounds_at_[best];
    return step_[best];
}

bool MtpBatch::run_on(cudaStream_t s) {
    static const bool apart = [] { const char* e = std::getenv("STRATA_TEST_MTP_APART"); return e && e[0] == '1'; }();   // a test knob: the unordered queue of its own that stalled
    if (s == cs_ || s == nullptr || apart) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) return false;
    delete od_;
    od_ = nullptr;
    for (auto& e : execs_) cudaGraphExecDestroy(e.second);
    execs_.clear();
    if (own_stream_) cudaStreamDestroy(cs_);
    own_stream_ = false;
    cs_ = s;
    return true;
}

bool MtpBatch::round(const float* hidden, const Row* rows, int T, int S, int32_t* out, float* prob, std::string& err) {
    return begin(hidden, rows, T, S, err) && finish(out, prob, err);
}
bool MtpBatch::begin(const float* hidden, const Row* rows, int T, int S, std::string& err) {
    if (!ready_ || T < 1 || T > kRows || S < 0 || S > kSlots || S > T) { err = "mtp batch: arguments out of range"; return false; }
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess && cur != device_) { err = "mtp batch: called on another card"; return false; }
    const int NH = (int) d_->g_->n_head, NKV = (int) d_->g_->n_head_kv;
    // each slot's new cells must continue its ring: a gap (a drafter switch, a restored conversation) empties it
    int lo[kSlots], hi[kSlots], cnt[kSlots] = {};
    for (int t = 0; t < T; ++t) {
        const int s = rows[t].slot, c = rows[t].cell;
        if (s < 0 || s >= slots_ || c < 0) { err = "mtp batch: a row's slot or cell"; return false; }
        if (cnt[s]++ == 0) lo[s] = hi[s] = c;
        lo[s] = std::min(lo[s], c); hi[s] = std::max(hi[s], c);
    }
    for (int s = 0; s < slots_; ++s)
        if (cnt[s] > 0) {
            if (hi[s] - lo[s] + 1 != cnt[s]) { err = "mtp batch: a slot's rows are not consecutive"; return false; }
            if (next_[s] != lo[s]) first_[s] = lo[s];
            next_[s] = hi[s] + 1;
        }
    // fewer shapes: the K/V rows in steps of 4 (the last row again: the same values to the same cell)
    const int Tp = std::min(kRows, (T + 3) / 4 * 4);
    for (int t = 0; t < Tp; ++t) {
        const Row& r = rows[std::min(t, T - 1)];
        h_in_[kTok + t] = r.token; h_in_[kSrc + t] = r.src; h_in_[kSlot + t] = r.slot; h_in_[kCell + t] = r.cell;
        for (int k = 0; k < NKV; ++k) h_in_[kPosK + t * NKV + k] = r.cell;
    }
    for (int i = 0; i < S; ++i) {
        const Row& r = rows[i];
        for (int k = 0; k < NH; ++k) h_in_[kPosQ + i * NH + k] = r.cell;
        h_in_[kDSlot + i] = r.slot; h_in_[kDLast + i] = r.cell; h_in_[kDFirst + i] = std::max(first_[r.slot], r.cell - W_ + 1);
        ((volatile int32_t*) h_out_)[i] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int nv = head_rows(rows, T, S);
    const Key key{Tp, S, nv, hidden};
    auto it = execs_.find(key);
    if (it == execs_.end()) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t x = nullptr;
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp batch: begin capture"; return false; }
        const bool ok = record(Tp, S, nv, hidden, err);
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        size_t nodes = 0;
        if (!ok || ce != cudaSuccess || cudaGraphInstantiate(&x, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (ok) err = std::string("mtp batch: capture: ") + cudaGetErrorString(ce);
            return false;
        }
        if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) { nodes = 0; (void) cudaGetLastError(); }
        cudaGraphDestroy(graph);
        if (od_ == nullptr && own_dispatch_enabled()) od_ = new OwnDispatch(device_, cs_);
        if (od_ != nullptr) od_->note(x, nodes);
        std::fprintf(stderr, "strata mtp batch: %d rows, %d drafts, %d words: %zu launches\n", Tp, S, nv, nodes);
        it = execs_.emplace(key, x).first;
    }
    STRATA_MIXER_LAUNCH(device_, cs_, "the batched MTP drafter's round");   // (debug builds)
    cudaError_t oe = cudaSuccess;
    const bool own = od_ != nullptr && od_->launch(it->second, 0, oe, [this](cudaGraphExec_t e) {
        for (auto& p : execs_) if (p.second == e) return true;
        return false; });
    if (!own) oe = cudaGraphLaunch(it->second, cs_);
    if (oe != cudaSuccess) { stuck_ = oe == cudaErrorLaunchTimeout; err = std::string("mtp batch: launch: ") + cudaGetErrorString(oe); return false; }
    (void) cudaStreamQuery(cs_);
    live_ = S;
    return true;
}

bool MtpBatch::finish(int32_t* out, float* prob, std::string& err) {
    const int S = live_;
    // the drafts, or the stream's end without them; never for ever: a grid barrier that is one group short does not end by itself
    static int test_stuck = [] { const char* e = std::getenv("STRATA_TEST_MTP_STUCK"); return e ? std::atoi(e) : 0; }();   // TEST: the n-th round's end is not seen
    const bool blind = test_stuck > 0 && --test_stuck == 0;
    const auto have = [&] {
        for (int i = S - 1; i >= 0; --i) if (((volatile int32_t*) h_out_)[i] < 0) return false;
        return S > 0;
    };
    uint32_t looks = 0;
    cudaError_t end = cudaErrorNotReady;
    const bool came = wait_bounded([&] {
        if (blind) return false;
        if (have()) return true;
        if ((++looks & (S > 0 ? 1023u : 15u)) == 0) end = cudaStreamQuery(cs_);
        return end != cudaErrorNotReady;
    }, [] { _mm_pause(); }, gpu_stall_s());
    if (!came) {
        stuck_ = true;
        err = "mtp batch: the round did not end within " + std::to_string((int) gpu_stall_s()) + " s: the card hangs";
        return false;
    }
    if (end != cudaErrorNotReady && end != cudaSuccess) { err = std::string("mtp batch: the round failed: ") + cudaGetErrorString(end); return false; }
    if (S == 0) return true;
    for (int i = 0; i < S; ++i) {
        out[i] = ((volatile int32_t*) h_out_)[i];
        if (prob) prob[i] = ((volatile float*) h_prob_)[i];
        if (out[i] < 0) { err = "mtp batch: no draft came back"; return false; }
    }
    return true;
}
}  // namespace strata::core
#endif
