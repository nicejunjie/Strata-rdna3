// Read-only inspection mode for the stock Basalt v2 pack and its optional .basalt.mtp sidecar.
//   strata-basalt-inspect PACK.basalt [PACK.basalt.mtp]
// Validates the header/meta/tensor/layout mapping and reports deliberately skipped vision tensors.
// Reads only headers/tables plus two tiny payload probes; does not open a GPU or modify any file.
#include "nc_gguf.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::nemochonk;
using namespace strata::nemochonk::basalt;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: %s PACK.basalt [PACK.basalt.mtp]\n", argv[0]);
        return 2;
    }
    const std::string pack_path = argv[1];
    NcGgufDir target;
    std::string err;
    if (!target.open(pack_path, err)) {
        std::fprintf(stderr, "BASALT INSPECT FAILED: %s\n", err.c_str());
        return 1;
    }
    const auto& map = target.basalt_mapping();
    std::printf("source_kind=%d (%s)\n", target.source_kind(),
                target.source_kind() == 1 ? "basalt target" : "basalt sidecar overlay");
    std::printf("%s\n", mapping_summary(map).c_str());
    std::printf("tensor_table=%zu\n", target.tensors().size());
    std::printf("blocks=%zu gdp=%d dsa=%d moe=%d dense=%d\n", map.block_mixer_sublayer.size(), 32, 8, 28, 4);
    for (size_t b = 0; b < map.block_mixer_sublayer.size(); ++b) {
        std::printf("block %2zu mixer_sublayer=%2d kind=%s moe_idx=%2d dense_sublayer=%2d\n", b,
                    map.block_mixer_sublayer[b], map.block_kind[b] == 0 ? "GDP" : "DSA",
                    map.block_moe_idx[b], map.block_dense_sublayer[b]);
    }
    if (std::getenv("BASALT_DUMP_MAP")) {
        for (const auto& t : map.tensors) {
            std::printf("map %s %s %u", t.name.c_str(), t.source.c_str(), (unsigned)t.gguf_type);
            for (int64_t d : t.dims) std::printf(" %lld", (long long)d);
            std::printf(" %llu\n", (unsigned long long)t.nbytes);
        }
    }
    std::printf("skipped_vision_tensors=%zu\n", map.skipped_vision.size());
    for (const auto& n : map.skipped_vision) std::printf("skip_vision %s\n", n.c_str());
    // Probe a norm, an MXFP8 dense slice, a diag synthesis and an expert slice through the exact read APIs.
    std::vector<float> f;
    if (!target.read_tensor_f32("blk.0.attn_norm.weight", f, err) || f.size() != 3072) {
        std::fprintf(stderr, "BASALT INSPECT FAILED (norm probe): %s\n", err.c_str()); return 1;
    }
    if (!target.read_tensor_f32("blk.0.attn_q.weight", f, err) || f.size() != 3072ull * 3072ull) {
        std::fprintf(stderr, "BASALT INSPECT FAILED (mxfp8 probe): %s\n", err.c_str()); return 1;
    }
    {
        double sa = 0; float mx = 0; int nan = 0;
        for (float v : f) { if (!std::isfinite(v)) ++nan; else { sa += std::fabs(v); mx = std::max(mx, std::fabs(v)); } }
        std::printf("probe_mxfp8_attn_q first=%.8g absmean=%.8g max=%.8g nonfinite=%d size=%zu\n",
                    f.empty() ? 0.0f : f[0], sa / (double)f.size(), mx, nan, f.size());
    }
    for (const char* probe : {"blk.0.attn_output.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"}) {
        if (!target.read_tensor_f32(probe, f, err)) {
            std::fprintf(stderr, "BASALT INSPECT FAILED (%s): %s\n", probe, err.c_str()); return 1;
        }
        double sa = 0; float mx = 0; int nan = 0;
        for (float v : f) { if (!std::isfinite(v)) ++nan; else { sa += std::fabs(v); mx = std::max(mx, std::fabs(v)); } }
        std::printf("probe %s first=%.8g absmean=%.8g max=%.8g nonfinite=%d size=%zu\n",
                    probe, f.empty() ? 0.0f : f[0], sa / (double)f.size(), mx, nan, f.size());
    }
    if (!target.read_tensor_f32("blk.0.hc_attn_mix.weight", f, err) || f.size() != 9) {
        std::fprintf(stderr, "BASALT INSPECT FAILED (retain diag probe): %s\n", err.c_str()); return 1;
    }
    std::printf("probe_retain_diag=(%.8g,%.8g,%.8g)\n", f[0], f[4], f[8]);
    {
        std::vector<uint8_t> raw(1671168);
        if (!target.read_slice("blk.3.ffn_up_exps.weight", 0, raw.data(), raw.size(), err) ||
            !target.read_slice("blk.3.ffn_up_exps.weight", 511ull * raw.size(), raw.data(), raw.size(), err) ||
            !target.read_slice("blk.3.ffn_down_exps.weight", 511ull * 1671168ull, raw.data(), raw.size(), err)) {
            std::fprintf(stderr, "BASALT INSPECT FAILED (expert probe): %s\n", err.c_str()); return 1;
        }
        std::printf("probe_expert_bank0_boundary_e0_e511_up_down=ok bytes=%zu\n", raw.size());
    }
    if (argc == 3) {
        NcGgufDir side;
        if (!side.open(argv[2], err)) {
            std::fprintf(stderr, "BASALT INSPECT FAILED (sidecar): %s\n", err.c_str()); return 1;
        }
        const auto& sm = side.basalt_mapping();
        std::printf("sidecar_source_kind=%d %s\n", side.source_kind(), mapping_summary(sm).c_str());
        const GgufTensorInfo* fuse = side.find("mtp_layers.0.nextn.fuse.weight");
        if (!fuse || fuse->qtype != NcQuantType::FP8_B32) {
            std::fprintf(stderr, "BASALT INSPECT FAILED (sidecar fuse missing)\n"); return 1;
        }
        std::printf("sidecar_fuse_bytes=%llu dims=%lldx%lld\n", (unsigned long long)fuse->nbytes,
                    (long long)fuse->dims[0], (long long)fuse->dims[1]);
        // Missing tensors come from the pack: router bias and indexer key projection.
        for (const char* n : {"mtp_layers.0.exp_probs_b.bias", "mtp_layers.0.indexer.attn_k.weight",
                              "mtp_layers.0.ffn_up_exps.weight"}) {
            if (!side.has(n)) { std::fprintf(stderr, "BASALT INSPECT FAILED: sidecar view missing %s\n", n); return 1; }
        }
        std::printf("sidecar_missing_from_overlay_resolved_from_pack=ok\n");
    }
    std::printf("BASALT INSPECT OK\n");
    return 0;
}
