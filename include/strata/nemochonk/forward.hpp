// include/strata/nemochonk/forward.hpp - reference forward state and prefix binding.
#pragma once

#include "strata/nemochonk/attention.hpp"
#include "strata/nemochonk/gdp.hpp"
#include "strata/nemochonk/moe.hpp"

#include <limits>
#include <vector>

namespace strata::nemochonk {

// Views used before/after the layer stack, plus the HC prefix present on every layer.
// Other layer tensors are looked up by the next forward stages as they are implemented.
struct PrefixWeights {
    TensorView token_embd, output, output_norm, hc_head_read;
    struct Layer {
        TensorView attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
    };
    std::vector<Layer> layers;

    static bool load(const GgufModel& model, const ModelSpec& spec, PrefixWeights& out, std::string& err) {
        auto bind = [&](const std::string& n, TensorView& v) { return tensor_view(model, n, v, err); };
        if (!bind("token_embd.weight", out.token_embd) || !bind("output.weight", out.output) ||
            !bind("output_norm.weight", out.output_norm) || !bind("hc_head_read.weight", out.hc_head_read)) return false;
        out.layers.resize((size_t)spec.n_layer);
        for (int il = 0; il < spec.n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& l = out.layers[(size_t)il];
            if (!bind(p + "attn_norm.weight", l.attn_norm) ||
                !bind(p + "hc_attn_read.weight", l.hc_attn_read) ||
                !bind(p + "hc_attn_write.weight", l.hc_attn_write) ||
                !bind(p + "hc_attn_mix.weight", l.hc_attn_mix)) return false;
        }
        return true;
    }
};

struct PrefixState {
    std::vector<std::vector<float>> streams; // [hc=3][n_embd]
    std::vector<float> cur;                  // normalized mixer input for the next layer
};

inline void init_streams(const PrefixWeights& w, uint32_t token_id, PrefixState& st) {
    const size_t E = (size_t)w.token_embd.row_elements();
    st.streams.assign(3, std::vector<float>(E));
    embedding_row(w.token_embd, token_id, st.streams[0].data());
    st.streams[1] = st.streams[0];
    st.streams[2] = st.streams[0];
}

// Apply one layer's HC read (the part before the recurrent/attention mixer).
inline void layer_read(const PrefixWeights& w, const ModelSpec& spec, int il, const PrefixState& st,
                       std::vector<float>& cur) {
    const auto& lw = w.layers[(size_t)il];
    const size_t hc = (size_t)spec.hc;
    std::vector<float> read(hc), norm((size_t)spec.n_embd), scratch;
    // Small vectors are stored with row width hc / n_embd.
    dequant_row(lw.hc_attn_read, 0, read.data(), hc);
    dequant_row(lw.attn_norm, 0, norm.data(), norm.size());
    hc_read(st.streams, read.data(), norm.data(), (float)spec.rms_eps, cur, scratch);
}

// Final HC head read + output norm: input `streams` of the last layer, output normalized vector.
inline void final_read(const PrefixWeights& w, const ModelSpec& spec, const PrefixState& st,
                       std::vector<float>& out, std::vector<float>& scratch) {
    const size_t hc = (size_t)spec.hc, E = (size_t)spec.n_embd;
    std::vector<float> read(hc), norm(E);
    dequant_row(w.hc_head_read, 0, read.data(), hc);
    dequant_row(w.output_norm, 0, norm.data(), E);
    out.assign(E, 0.0f);
    for (size_t s = 0; s < hc; ++s)
        for (size_t i = 0; i < E; ++i) out[i] += read[s] * st.streams[s][i];
    scratch.assign(E, 0.0f);
    rmsnorm(out.data(), norm.data(), (int64_t)E, (float)spec.rms_eps, scratch.data());
    out.swap(scratch);
}

inline void output_logits(const PrefixWeights& w, const std::vector<float>& normalized,
                          std::vector<float>& logits) {
    linear(w.output, normalized, logits);
}

inline GdpParams gdp_params(const ModelSpec& spec) {
    GdpParams p;
    p.H = spec.ssm_groups; p.D = spec.ssm_state; p.inner = spec.ssm_inner; p.conv = spec.ssm_conv;
    p.rms_eps = (float)spec.rms_eps;
    return p;
}

inline MoeParams moe_params(const ModelSpec& spec, const LayerSpec& l) {
    MoeParams p;
    p.n_expert = spec.n_expert; p.n_expert_used = spec.n_expert_used;
    p.latent = spec.moe_latent; p.expert_ff = l.expert_feed_forward;
    p.weights_scale = (float)spec.expert_weights_scale; p.rms_eps = (float)spec.rms_eps;
    return p;
}

struct ModelState {
    std::vector<AttentionState> attn; // indexed by layer; unused for recurrent
    std::vector<GdpLayerState> gdp;   // indexed by layer; unused for attention
    int64_t position = 0;

    void init(const ModelSpec& spec, int64_t max_context) {
        attn.resize((size_t)spec.n_layer);
        gdp.resize((size_t)spec.n_layer);
        position = 0;
        const int64_t cap = std::min<int64_t>(max_context, spec.idx_top_k);
        for (const auto& l : spec.layers) {
            if (l.attention == AttentionKind::Attention)
                attn[(size_t)l.layer].init(spec.n_head, spec.head_dim, cap);
            else
                gdp[(size_t)l.layer].init(gdp_params(spec));
        }
    }
};

inline void argmax(const std::vector<float>& logits, uint32_t& token, float* best_out = nullptr) {
    if (logits.empty()) throw std::invalid_argument("argmax: empty logits");
    size_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) if (logits[i] > logits[best]) best = i;
    token = (uint32_t)best;
    if (best_out) *best_out = logits[best];
}

// One full forward pass for one token; KV/GDP states advance by one position.
inline bool forward_token(const GgufModel& model, const ModelSpec& spec, const PrefixWeights& pw,
                          ModelState& st, uint32_t token_id, std::vector<float>& logits, std::string& err) {
    auto get = [&](const std::string& n, TensorView& v) { return tensor_view(model, n, v, err); };
    const size_t E = (size_t)spec.n_embd, H = (size_t)spec.hc;
    if (st.position >= spec.idx_top_k) { err = "reference forward: context above indexer_top_k needs the lightning indexer"; return false; }
    PrefixState ps;
    ps.streams.assign(H, std::vector<float>(E));
    embedding_row(pw.token_embd, token_id, ps.streams[0].data());
    for (size_t s = 1; s < H; ++s) ps.streams[s] = ps.streams[0];
    std::vector<float> cur, mixout, routed, ffn_in, ffn_out, hidden, readv(H), normv(E), mixv(H * H), writev(H);
    std::vector<std::vector<float>> scratch(1);
    for (const LayerSpec& l : spec.layers) {
        const std::string p = "blk." + std::to_string(l.layer) + ".";
        const auto& lw = pw.layers[(size_t)l.layer];
        // HC read for mixer input
        dequant_row(lw.hc_attn_read, 0, readv.data(), (uint64_t)H);
        dequant_row(lw.attn_norm, 0, normv.data(), (uint64_t)E);
        hc_read(ps.streams, readv.data(), normv.data(), (float)spec.rms_eps, cur, scratch[0]);
        // MoE shortcut comes from streams BEFORE the attention update (upstream build_trunk)
        if (l.ffn == FfnKind::MoE) {
            TensorView hc_moe_read, pre_norm;
            if (!get(p + "hc_moe_read.weight", hc_moe_read) || !get(p + "ffn_pre_exp_norm.weight", pre_norm)) return false;
            dequant_row(hc_moe_read, 0, readv.data(), (uint64_t)H);
            dequant_row(pre_norm, 0, normv.data(), (uint64_t)E);
            hc_read(ps.streams, readv.data(), normv.data(), (float)spec.rms_eps, routed, scratch[0]);
        }
        // mixer
        if (l.attention == AttentionKind::Recurrent) {
            GdpLayerViews gv;
            const char* gn[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                "ssm_alpha.weight", "ssm_beta.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_conv1d.weight",
                "ssm_norm.weight", "attn_output.weight"};
            TensorView* gvw[] = {&gv.wq, &gv.wk, &gv.wv, &gv.wg, &gv.ssm_alpha, &gv.ssm_beta, &gv.ssm_a,
                &gv.ssm_dt_bias, &gv.ssm_conv1d, &gv.ssm_norm, &gv.wo};
            for (size_t i = 0; i < sizeof(gn) / sizeof(gn[0]); ++i) if (!get(p + gn[i], *gvw[i])) return false;
            gdp_forward_layer(gv, gdp_params(spec), st.gdp[(size_t)l.layer], cur, mixout);
        } else {
            AttentionViews av;
            if (!get(p + "attn_q.weight", av.q) || !get(p + "attn_k.weight", av.k) ||
                !get(p + "attn_v.weight", av.v) || !get(p + "attn_output.weight", av.out)) return false;
            try { attention_step(av, st.attn[(size_t)l.layer], cur, mixout); }
            catch (const std::exception& e) { err = e.what(); return false; }
        }
        // HC attention update
        for (size_t r = 0; r < H; ++r) dequant_row(lw.hc_attn_mix, r, mixv.data() + r * H, H);
        dequant_row(lw.hc_attn_write, 0, writev.data(), (uint64_t)H);
        hc_write(ps.streams, mixv.data(), writev.data(), mixout);

        if (l.ffn == FfnKind::None) continue;
        // HC read for FFN input from streams AFTER attention update
        TensorView hc_ffn_read, ffn_norm;
        if (!get(p + "hc_ffn_read.weight", hc_ffn_read) || !get(p + "ffn_norm.weight", ffn_norm)) return false;
        dequant_row(hc_ffn_read, 0, readv.data(), (uint64_t)H);
        dequant_row(ffn_norm, 0, normv.data(), (uint64_t)E);
        hc_read(ps.streams, readv.data(), normv.data(), (float)spec.rms_eps, ffn_in, scratch[0]);
        if (l.ffn == FfnKind::Dense) {
            TensorView up, down;
            if (!get(p + "ffn_up.weight", up) || !get(p + "ffn_down.weight", down)) return false;
            dense_ffn(up, down, ffn_in, ffn_out, hidden);
        } else {
            MoeViews mv;
            if (!get(p + "ffn_gate_inp.weight", mv.gate_inp) || !get(p + "exp_probs_b.bias", mv.exp_probs_b) ||
                !get(p + "ffn_latent_down.weight", mv.latent_down) || !get(p + "ffn_latent_up.weight", mv.latent_up) ||
                !get(p + "ffn_routed_norm.weight", mv.routed_norm) || !get(p + "ffn_up_exps.weight", mv.up_exps) ||
                !get(p + "ffn_down_exps.weight", mv.down_exps) || !get(p + "ffn_up_shexp.weight", mv.up_shexp) ||
                !get(p + "ffn_down_shexp.weight", mv.down_shexp)) return false;
            moe_forward(mv, moe_params(spec, l), ffn_in, routed, ffn_out);
        }
        // HC FFN update
        TensorView hc_ffn_mix, hc_ffn_write;
        if (!get(p + "hc_ffn_mix.weight", hc_ffn_mix) || !get(p + "hc_ffn_write.weight", hc_ffn_write)) return false;
        for (size_t r = 0; r < H; ++r) dequant_row(hc_ffn_mix, r, mixv.data() + r * H, H);
        dequant_row(hc_ffn_write, 0, writev.data(), (uint64_t)H);
        hc_write(ps.streams, mixv.data(), writev.data(), ffn_out);
    }
    std::vector<float> final_hidden, scratch_final;
    final_read(pw, spec, ps, final_hidden, scratch_final);
    output_logits(pw, final_hidden, logits);
    ++st.position;
    return true;
}

} // namespace strata::nemochonk
