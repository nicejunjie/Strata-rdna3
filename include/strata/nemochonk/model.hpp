// include/strata/nemochonk/model.hpp - native NemoChonk artifact contract.
//
// Parses the nemochonk GGUF metadata through Strata's artifact reader and validates the complete
// tensor directory of the two-shard MXFP4_MOE artifact. No model math lives here yet; this is the
// loader floor for the native backend (docs/rdna3/NEMOCHONK.md, milestone M1).
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

enum class AttentionKind { Recurrent, Attention };
enum class FfnKind { None, Dense, MoE };

struct LayerSpec {
    int layer = 0;
    AttentionKind attention = AttentionKind::Recurrent;
    FfnKind ffn = FfnKind::None;
    int64_t feed_forward = 0;
    int64_t expert_feed_forward = 0;
    int64_t head_count_kv = 0;
};

struct ModelSpec {
    int64_t n_layer = 0;
    int64_t n_embd = 0;
    int64_t n_head = 0;
    int64_t head_dim = 0;
    int64_t n_expert = 0;
    int64_t n_expert_used = 0;
    int64_t n_expert_shared = 0;
    int64_t moe_latent = 0;
    int64_t ssm_groups = 0;
    int64_t ssm_state = 0;
    int64_t ssm_inner = 0;
    int64_t ssm_conv = 0;
    int64_t hc = 0;
    int64_t idx_heads = 0;
    int64_t idx_dim = 0;
    int64_t idx_top_k = 0;
    int64_t vocab = 0;
    double rms_eps = 0.0;
    double expert_weights_scale = 3.16;
    std::vector<LayerSpec> layers;

    std::vector<int> attention_layers() const {
        std::vector<int> out;
        for (const auto& l : layers) if (l.attention == AttentionKind::Attention) out.push_back(l.layer);
        return out;
    }
    int64_t count_attention() const { return (int64_t)attention_layers().size(); }
    int64_t count_recurrent() const { return n_layer - count_attention(); }
    int64_t count_ffn(FfnKind k) const {
        int64_t n = 0;
        for (const auto& l : layers) n += l.ffn == k;
        return n;
    }
};

namespace detail {

inline std::string meta_key(const char* k) { return std::string("nemochonk.") + k; }

inline bool read_i64(const GgufFile& f, const std::string& key, int64_t& out, std::string& err) {
    const MetaValue* v = f.get(key);
    if (!v || !v->is_num()) { err = "missing or non-numeric metadata " + key; return false; }
    out = (int64_t)v->num();
    return true;
}

inline bool read_i64_array(const GgufFile& f, const std::string& key, std::vector<int64_t>& out, std::string& err) {
    const MetaValue* v = f.get(key);
    if (!v || v->type != MetaType::ARRAY) { err = "missing array metadata " + key; return false; }
    out.clear();
    out.reserve(v->items.size());
    for (const auto& it : v->items) out.push_back((int64_t)it.num());
    return true;
}

} // namespace detail

inline bool read_model_spec(const GgufFile& f, ModelSpec& s, std::string& err) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "nemochonk") {
        err = "not a nemochonk GGUF (general.architecture must be 'nemochonk')";
        return false;
    }
    struct Field { const char* key; int64_t* dst; };
    const Field fields[] = {
        {"block_count", &s.n_layer}, {"embedding_length", &s.n_embd},
        {"attention.head_count", &s.n_head}, {"attention.key_length", &s.head_dim},
        {"expert_count", &s.n_expert}, {"expert_used_count", &s.n_expert_used},
        {"expert_shared_count", &s.n_expert_shared}, {"moe_latent_size", &s.moe_latent},
        {"ssm.group_count", &s.ssm_groups}, {"ssm.state_size", &s.ssm_state},
        {"ssm.inner_size", &s.ssm_inner}, {"ssm.conv_kernel", &s.ssm_conv},
        {"hyper_connection.count", &s.hc}, {"attention.indexer.head_count", &s.idx_heads},
        {"attention.indexer.key_length", &s.idx_dim}, {"attention.indexer.top_k", &s.idx_top_k},
        {"vocab_size", &s.vocab},
    };
    for (const auto& x : fields)
        if (!detail::read_i64(f, detail::meta_key(x.key), *x.dst, err)) return false;
    const MetaValue* eps = f.get(detail::meta_key("attention.layer_norm_rms_epsilon"));
    if (!eps || !eps->is_num()) { err = "missing nemochonk.attention.layer_norm_rms_epsilon"; return false; }
    s.rms_eps = eps->num();
    const MetaValue* wscale = f.get(detail::meta_key("expert_weights_scale"));
    if (!wscale || !wscale->is_num()) { err = "missing nemochonk.expert_weights_scale"; return false; }
    s.expert_weights_scale = wscale->num();
    std::vector<int64_t> head_kv, ffn, expert_ffn;
    if (!detail::read_i64_array(f, detail::meta_key("attention.head_count_kv"), head_kv, err)) return false;
    if (!detail::read_i64_array(f, detail::meta_key("feed_forward_length"), ffn, err)) return false;
    if (!detail::read_i64_array(f, detail::meta_key("expert_feed_forward_length"), expert_ffn, err)) return false;
    if ((int64_t)head_kv.size() != s.n_layer || (int64_t)ffn.size() != s.n_layer ||
        (int64_t)expert_ffn.size() != s.n_layer) {
        err = "per-layer metadata arrays do not match block_count";
        return false;
    }
    if (s.n_layer <= 0 || s.n_embd <= 0 || s.n_head <= 0 || s.head_dim <= 0 || s.vocab <= 0 ||
        s.n_expert <= 0 || s.n_expert_used <= 0 || s.n_expert_used > s.n_expert ||
        s.hc != 3 || s.n_expert_shared != 1 || s.ssm_conv != 4 || s.ssm_groups <= 0 ||
        s.ssm_inner % s.ssm_groups != 0) {
        err = "unsupported nemochonk hyper-parameters";
        return false;
    }
    s.layers.clear();
    for (int64_t i = 0; i < s.n_layer; ++i) {
        LayerSpec l;
        l.layer = (int)i;
        l.head_count_kv = head_kv[i];
        l.feed_forward = ffn[i];
        l.expert_feed_forward = expert_ffn[i];
        if (head_kv[i] == 0) l.attention = AttentionKind::Recurrent;
        else if (head_kv[i] == 1) l.attention = AttentionKind::Attention;
        else { err = "layer " + std::to_string(i) + ": unsupported head_count_kv " + std::to_string(head_kv[i]); return false; }
        if (expert_ffn[i] > 0 && ffn[i] != 0) {
            err = "layer " + std::to_string(i) + ": both dense FFN and experts present";
            return false;
        }
        l.ffn = expert_ffn[i] > 0 ? FfnKind::MoE : (ffn[i] > 0 ? FfnKind::Dense : FfnKind::None);
        s.layers.push_back(l);
    }
    return true;
}

inline bool validate_tensor_directory(const GgufModel& m, const ModelSpec& s, std::string& err) {
    const int64_t E = s.n_embd, V = s.vocab, H = s.n_head, D = s.head_dim;
    const int64_t h = s.ssm_groups, d = s.ssm_state, inner = s.ssm_inner, v = inner / h;
    constexpr int64_t r = 3;
    std::set<std::string> expected;
    auto shape = [](std::vector<uint64_t> out) {
        while (out.size() < 4) out.push_back(1);
        return out;
    };
    auto expect = [&](const std::string& name, std::vector<uint64_t> sh, uint32_t type) {
        expected.insert(name);
        size_t shard = 0;
        const TensorInfo* t = m.find(name, &shard);
        if (!t) { err = "missing tensor " + name; return false; }
        if (t->shape != sh) {
            std::ostringstream o; o << name << ": shape ["; for (auto x : t->shape) o << x << " ";
            o << "] expected ["; for (auto x : sh) o << x << " "; o << "]";
            err = o.str(); return false;
        }
        if (t->type != type) {
            err = name + ": type " + t->type_name() + ", expected " + ggml_type_name(type);
            return false;
        }
        if (!m.in_bounds(*t, shard)) { err = name + ": payload outside its shard"; return false; }
        return true;
    };
    const uint32_t F32 = 0, F16 = 1, Q8_0 = 8, MXFP4 = 39;
    auto vec = [](int64_t a) { return std::vector<uint64_t>{(uint64_t)a}; };
    auto mat = [](int64_t a, int64_t b) { return std::vector<uint64_t>{(uint64_t)a, (uint64_t)b}; };
    auto cube = [](int64_t a, int64_t b, int64_t c) { return std::vector<uint64_t>{(uint64_t)a, (uint64_t)b, (uint64_t)c}; };
    if (!expect("token_embd.weight", shape(mat(E, V)), Q8_0) ||
        !expect("output.weight", shape(mat(E, V)), Q8_0) ||
        !expect("output_norm.weight", shape(vec(E)), F32) ||
        !expect("hc_head_read.weight", shape(vec(s.hc)), F32)) return false;

    for (const LayerSpec& l : s.layers) {
        const std::string p = "blk." + std::to_string(l.layer) + ".";
        auto add = [&](const char* name, std::vector<uint64_t> sh, uint32_t type) {
            return expect(p + name, std::move(sh), type);
        };
        if (!add("attn_norm.weight", shape(vec(E)), F32) ||
            !add("hc_attn_read.weight", shape(vec(s.hc)), F32) ||
            !add("hc_attn_write.weight", shape(vec(s.hc)), F32) ||
            !add("hc_attn_mix.weight", shape(mat(s.hc, s.hc)), F16)) return false;
        if (l.attention == AttentionKind::Recurrent) {
            if (!add("attn_q.weight", shape(mat(E, h * d)), Q8_0) ||
                !add("attn_k.weight", shape(mat(E, h * d * r)), Q8_0) ||
                !add("attn_v.weight", shape(mat(E, inner * r)), Q8_0) ||
                !add("attn_output.weight", shape(mat(inner, E)), Q8_0) ||
                !add("attn_gate.weight", shape(mat(E, inner)), Q8_0) ||
                !add("ssm_a.weight", shape(vec(h)), F32) ||
                !add("ssm_alpha.weight", shape(mat(E, h)), Q8_0) ||
                !add("ssm_beta.weight", shape(mat(E, h * r)), Q8_0) ||
                !add("ssm_conv1d.weight", shape(mat(s.ssm_conv, h * (d + r * (d + v)))), F32) ||
                !add("ssm_dt.bias", shape(vec(h)), F32) ||
                !add("ssm_norm.weight", shape(vec(inner)), F32)) return false;
        } else {
            if (!add("attn_q.weight", shape(mat(E, H * D)), Q8_0) ||
                !add("attn_k.weight", shape(mat(E, D)), Q8_0) ||
                !add("attn_v.weight", shape(mat(E, D)), Q8_0) ||
                !add("attn_output.weight", shape(mat(H * D, E)), Q8_0) ||
                !add("indexer.attn_k.weight", shape(mat(E, s.idx_dim)), Q8_0) ||
                !add("indexer.attn_q_b.weight", shape(mat(E, s.idx_dim * s.idx_heads)), Q8_0) ||
                !add("indexer.proj.weight", shape(mat(E, s.idx_heads)), Q8_0) ||
                !add("indexer.k_norm.weight", shape(vec(s.idx_dim)), F32) ||
                !add("indexer.k_norm.bias", shape(vec(s.idx_dim)), F32) ||
                !add("indexer.q_norm.weight", shape(vec(E)), F32) ||
                !add("indexer.q_norm.bias", shape(vec(E)), F32)) return false;
        }
        if (l.ffn != FfnKind::None) {
            if (!add("ffn_norm.weight", shape(vec(E)), F32) ||
                !add("hc_ffn_read.weight", shape(vec(s.hc)), F32) ||
                !add("hc_ffn_write.weight", shape(vec(s.hc)), F32) ||
                !add("hc_ffn_mix.weight", shape(mat(s.hc, s.hc)), F16)) return false;
        }
        if (l.ffn == FfnKind::Dense) {
            if (!add("ffn_up.weight", shape(mat(E, l.feed_forward)), Q8_0) ||
                !add("ffn_down.weight", shape(mat(l.feed_forward, E)), Q8_0)) return false;
        } else if (l.ffn == FfnKind::MoE) {
            const int64_t ff = l.expert_feed_forward, L = s.moe_latent, N = s.n_expert;
            if (!add("hc_moe_read.weight", shape(vec(s.hc)), F32) ||
                !add("ffn_pre_exp_norm.weight", shape(vec(E)), F32) ||
                !add("ffn_gate_inp.weight", shape(mat(E, N)), F32) ||
                !add("ffn_latent_down.weight", shape(mat(E, L)), Q8_0) ||
                !add("ffn_latent_up.weight", shape(mat(L, E)), Q8_0) ||
                !add("ffn_routed_norm.weight", shape(vec(L)), F32) ||
                !add("ffn_up_shexp.weight", shape(mat(E, ff)), Q8_0) ||
                !add("ffn_down_shexp.weight", shape(mat(ff, E)), Q8_0) ||
                !add("ffn_up_exps.weight", shape(cube(L, ff, N)), MXFP4) ||
                !add("ffn_down_exps.weight", shape(cube(ff, L, N)), MXFP4) ||
                !add("exp_probs_b.bias", shape(vec(N)), F32)) return false;
        }
    }
    for (size_t si = 0; si < m.size(); ++si)
        for (const TensorInfo& t : m.shard(si).tensors())
            if (!expected.count(t.name)) { err = "unexpected tensor " + t.name; return false; }
    return true;
}

inline std::vector<std::string> model_shards(const std::filesystem::path& input) {
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    if (fs::is_directory(input)) {
        std::vector<fs::path> paths;
        for (const auto& e : fs::directory_iterator(input))
            if (e.is_regular_file() && e.path().extension() == ".gguf") paths.push_back(e.path());
        std::sort(paths.begin(), paths.end());
        for (const auto& p : paths) out.push_back(p.string());
    } else {
        out.push_back(input.string());
    }
    return out;
}

} // namespace strata::nemochonk
