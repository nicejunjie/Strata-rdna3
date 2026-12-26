// src/nemochonk/nemochonk_main.cpp - strata-nemochonk loader/inspection entry point.
//
// M1 begins here: mmap both GGUF shards through Strata's artifact reader, read the typed
// nemochonk model spec, and validate the complete tensor contract before any math is added.
#include "strata/nemochonk/forward.hpp"
#include "strata/nemochonk/gdp.hpp"
#include "strata/nemochonk/hip_backend.hpp"
#include "strata/nemochonk/model.hpp"
#include "strata/nemochonk/weights.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
#ifdef _OPENMP
    // Tuned for this server: 24 heads match the 24 GDP groups; overridable via OMP_NUM_THREADS.
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(24);
#endif
    if (argc < 2) {
        std::cerr << "usage: strata-nemochonk <MXFP4_MOE directory | any GGUF shard> [--tokens ID,ID,...] [--max-new N]\n";
        return 2;
    }
    std::vector<uint32_t> prompt_ids;
    int max_new = 0;
    bool use_hip = false;
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--tokens" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string item;
                while (std::getline(ss, item, ',')) if (!item.empty()) prompt_ids.push_back((uint32_t)std::stoul(item));
            } else if (a == "--max-new" && i + 1 < argc) {
                max_new = std::stoi(argv[++i]);
            } else if (a == "--hip") {
                use_hip = true;
            } else {
                std::cerr << "unknown argument: " << a << "\n";
                return 2;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "bad arguments: " << e.what() << "\n";
        return 2;
    }
    try {
        const std::vector<std::string> shards = strata::nemochonk::model_shards(argv[1]);
        if (shards.empty()) {
            std::cerr << "strata-nemochonk: no .gguf shards found at " << argv[1] << "\n";
            return 1;
        }
        strata::GgufModel model(shards);
        strata::nemochonk::ModelSpec spec;
        std::string err;
        if (!strata::nemochonk::read_model_spec(model.meta(), spec, err) ||
            !strata::nemochonk::validate_tensor_directory(model, spec, err)) {
            std::cerr << "strata-nemochonk: " << err << "\n";
            return 1;
        }
        uint64_t total_bytes = 0;
        uint64_t per_type[147] = {};
        for (size_t si = 0; si < model.size(); ++si)
            for (const auto& t : model.shard(si).tensors()) {
                const uint64_t b = strata::tensor_payload_bytes(t);
                total_bytes += b;
                if (t.type < 147) per_type[t.type] += b;
            }
        std::cout << "architecture: nemochonk\n"
                  << "shards: " << model.size() << "\n"
                  << "tensors: " << [&] { uint64_t n = 0; for (size_t i = 0; i < model.size(); ++i) n += model.shard(i).tensors().size(); return n; }() << "\n"
                  << "layers: " << spec.n_layer << " (attention " << spec.count_attention()
                  << ", recurrent " << spec.count_recurrent() << ")\n"
                  << "ffn: moe " << spec.count_ffn(strata::nemochonk::FfnKind::MoE)
                  << ", dense " << spec.count_ffn(strata::nemochonk::FfnKind::Dense)
                  << ", none " << spec.count_ffn(strata::nemochonk::FfnKind::None) << "\n"
                  << "attention layers:";
        for (int il : spec.attention_layers()) std::cout << " " << il;
        std::cout << "\nweight payload: " << std::fixed << std::setprecision(3)
                  << (double)total_bytes / (1024.0 * 1024.0 * 1024.0) << " GiB\n";
        for (int t : {0, 1, 8, 39}) {
            if (!per_type[t]) continue;
            std::cout << "  " << std::left << std::setw(8) << strata::ggml_type_name((uint32_t)t)
                      << std::right << std::setw(8) << std::fixed << std::setprecision(3)
                      << (double)per_type[t] / (1024.0 * 1024.0 * 1024.0) << " GiB\n";
        }
        // Read one real row of every encoding from both shards; proves typed views + reference decode.
        const char* samples[] = {
            "token_embd.weight",              // Q8_0, shard 1
            "blk.0.hc_attn_mix.weight",       // F16, shard 1
            "blk.0.attn_norm.weight",         // F32, shard 1
            "blk.3.ffn_up_exps.weight",       // MXFP4, shard 1
            "blk.37.ffn_down_exps.weight",    // MXFP4, shard 2
        };
        std::cout << "reference row samples:\n";
        for (const char* name : samples) {
            strata::nemochonk::TensorView v;
            if (!strata::nemochonk::tensor_view(model, name, v, err)) {
                std::cerr << "strata-nemochonk: " << err << "\n";
                return 1;
            }
            const uint64_t n = std::min<uint64_t>(v.row_elements(), 64);
            std::vector<float> row((size_t)n);
            strata::nemochonk::dequant_row(v, 0, row.data(), n);
            double sum = 0.0;
            for (float x : row) {
                if (!std::isfinite(x)) {
                    std::cerr << "strata-nemochonk: non-finite value in " << name << "\n";
                    return 1;
                }
                sum += x;
            }
            std::cout << "  " << std::left << std::setw(26) << v.type_name() << std::right
                      << std::setw(4) << n << " values, sum " << std::fixed << std::setprecision(6) << sum
                      << "  " << name << "\n";
        }
        // Real prefix probe: embedding -> 3 streams -> layer 0 HC read + RMSNorm.
        strata::nemochonk::PrefixWeights pw;
        if (!strata::nemochonk::PrefixWeights::load(model, spec, pw, err)) {
            std::cerr << "strata-nemochonk: " << err << "\n";
            return 1;
        }
        strata::nemochonk::PrefixState st;
        strata::nemochonk::init_streams(pw, 1, st);
        std::vector<float> cur;
        strata::nemochonk::layer_read(pw, spec, 0, st, cur);
        double sq = 0.0;
        for (float x : cur) {
            if (!std::isfinite(x)) { std::cerr << "strata-nemochonk: non-finite prefix activation\n"; return 1; }
            sq += (double)x * x;
        }
        std::vector<float> fin, scratch;
        strata::nemochonk::final_read(pw, spec, st, fin, scratch);
        double fsq = 0.0;
        for (float x : fin) {
            if (!std::isfinite(x)) { std::cerr << "strata-nemochonk: non-finite final_read probe\n"; return 1; }
            fsq += (double)x * x;
        }
        std::cout << "prefix probe: token 1 embedding -> 3 streams; layer0 read L2=" << std::sqrt(sq)
                  << "; final_read probe L2=" << std::sqrt(fsq) << "\n";

        // Real layer-0 GDP mixer on the normalized prefix activation (token 1, cache empty).
        strata::nemochonk::GdpLayerViews gw;
        const char* gnames[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
            "ssm_alpha.weight", "ssm_beta.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_conv1d.weight",
            "ssm_norm.weight", "attn_output.weight"};
        strata::nemochonk::TensorView* gviews[] = {&gw.wq, &gw.wk, &gw.wv, &gw.wg, &gw.ssm_alpha,
            &gw.ssm_beta, &gw.ssm_a, &gw.ssm_dt_bias, &gw.ssm_conv1d, &gw.ssm_norm, &gw.wo};
        for (size_t i = 0; i < sizeof(gnames) / sizeof(gnames[0]); ++i)
            if (!strata::nemochonk::tensor_view(model, std::string("blk.0.") + gnames[i], *gviews[i], err)) {
                std::cerr << "strata-nemochonk: " << err << "\n";
                return 1;
            }
        strata::nemochonk::GdpParams gp;
        gp.H = spec.ssm_groups; gp.D = spec.ssm_state; gp.inner = spec.ssm_inner; gp.conv = spec.ssm_conv;
        gp.rms_eps = (float)spec.rms_eps;
        strata::nemochonk::GdpLayerState gst; gst.init(gp);
        std::vector<float> gdp_out;
        strata::nemochonk::gdp_forward_layer(gw, gp, gst, cur, gdp_out);
        double gsq = 0.0;
        for (float x : gdp_out) {
            if (!std::isfinite(x)) { std::cerr << "strata-nemochonk: non-finite GDP activation\n"; return 1; }
            gsq += (double)x * x;
        }
        std::cout << "gdp probe: layer0 GDP mixer on real weights L2=" << std::sqrt(gsq)
                  << " (width " << gdp_out.size() << ")\n";
        std::cout << "AUDIT PASSED\n";
        if (prompt_ids.empty()) return 0;

        // Native generation; --hip accelerates the large quantized GEMVs.
        if (use_hip) {
            if (!strata::nemochonk::enable_hip_matvec(err)) {
                std::cerr << "strata-nemochonk --hip: " << err << "\n";
                return 1;
            }
            std::cout << "HIP matvec enabled (F32/F16/Q8_0/MXFP4)\n" << std::flush;
        }
        strata::nemochonk::ModelState state;
        state.init(spec, std::min<int64_t>(spec.idx_top_k, (int64_t)prompt_ids.size() + max_new + 1));
        std::vector<float> logits;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (!strata::nemochonk::forward_token(model, spec, pw, state, prompt_ids[i], logits, err)) {
                std::cerr << "strata-nemochonk forward: " << err << "\n";
                return 1;
            }
            std::cerr << "prompt token " << (i + 1) << "/" << prompt_ids.size() << " done\n";
        }
        std::vector<uint32_t> generated;
        for (int i = 0; i < max_new; ++i) {
            uint32_t tok = 0;
            float best = 0.0f;
            strata::nemochonk::argmax(logits, tok, &best);
            generated.push_back(tok);
            std::cout << "generated[" << i << "]=" << tok << " logit=" << best << "\n" << std::flush;
            if (i + 1 < max_new) {
                if (!strata::nemochonk::forward_token(model, spec, pw, state, tok, logits, err)) {
                    std::cerr << "strata-nemochonk forward: " << err << "\n";
                    return 1;
                }
            }
        }
        std::cout << "generated:";
        for (uint32_t t : generated) std::cout << " " << t;
        std::cout << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "strata-nemochonk: " << e.what() << "\n";
        return 1;
    }
}
