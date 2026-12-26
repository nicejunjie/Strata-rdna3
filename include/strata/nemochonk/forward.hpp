// include/strata/nemochonk/forward.hpp - reference forward state and prefix binding.
#pragma once

#include "strata/nemochonk/ops.hpp"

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

} // namespace strata::nemochonk
