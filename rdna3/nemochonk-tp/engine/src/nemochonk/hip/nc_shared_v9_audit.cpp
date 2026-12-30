// Phase 11.6 CPU audit: mapped source ranges + prepared-byte fingerprints for the
// stock v9 EAGLE-3 draft view and target-owned tensors of both targets.
// Usage: nc_shared_v9_audit STOCK.basalt STOCK.basalt.mtp UNCENSORED_GGUF_DIR
#include "nc_gguf.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {
struct Sha256 {
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint64_t bits = 0;
    uint8_t buf[64]; size_t n = 0;
    static uint32_t ror(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = ((uint32_t)p[i*4]<<24)|((uint32_t)p[i*4+1]<<16)|((uint32_t)p[i*4+2]<<8)|p[i*4+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i-15],7)^ror(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = ror(w[i-2],17)^ror(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1=ror(e,6)^ror(e,11)^ror(e,25), ch=(e&f)^((~e)&g);
            uint32_t t1=hh+S1+ch+k[i]+w[i];
            uint32_t S0=ror(a,2)^ror(a,13)^ror(a,22), maj=(a&b)^(a&c)^(b&c);
            uint32_t t2=S0+maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = (const uint8_t*)data;
        bits += (uint64_t)len * 8u;
        while (len) {
            size_t take = std::min(len, 64 - n);
            std::memcpy(buf + n, p, take); n += take; p += take; len -= take;
            if (n == 64) { block(buf); n = 0; }
        }
    }
    std::string hex() {
        uint64_t b = bits;
        uint8_t one = 0x80; update(&one, 1);
        uint8_t zero = 0;
        while (n != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[7-i] = (uint8_t)(b >> (i*8));
        update(lenb, 8);
        std::string s;
        char tmp[9];
        for (int i = 0; i < 8; ++i) { std::snprintf(tmp, sizeof(tmp), "%08x", h[i]); s += tmp; }
        return s;
    }
};

void print_tensor(const char* label, const NcGgufDir& dir, const std::string& name, bool full, size_t sample_bytes = 1u<<20) {
    const GgufTensorInfo* ti = dir.find(name);
    if (!ti) { std::printf("{\"label\":\"%s\",\"name\":\"%s\",\"present\":false}\n", label, name.c_str()); return; }
    std::string err;
    Sha256 sha;
    size_t hashed = 0;
    if (full || ti->nbytes <= sample_bytes) {
        std::vector<uint8_t> buf((size_t)ti->nbytes);
        if (!dir.read_tensor(name, buf.data(), buf.size(), err)) {
            std::printf("{\"label\":\"%s\",\"name\":\"%s\",\"error\":\"%s\"}\n", label, name.c_str(), err.c_str()); return;
        }
        sha.update(buf.data(), buf.size()); hashed = buf.size();
    } else {
        size_t sample = sample_bytes;
        if (ti->basalt_kind == (uint8_t)basalt::VKind::Mxfp8 + 1) sample -= sample % 132u;
        std::vector<uint8_t> buf(sample);
        if (!dir.read_slice(name, 0, buf.data(), buf.size(), err)) {
            std::printf("{\"label\":\"%s\",\"name\":\"%s\",\"error\":\"%s\"}\n", label, name.c_str(), err.c_str()); return;
        }
        sha.update(buf.data(), buf.size()); hashed = buf.size();
    }
    std::string shard = (ti->shard_idx >= 0 && ti->shard_idx < (int)dir.shard_paths().size()) ? dir.shard_paths()[(size_t)ti->shard_idx] : "";
    std::printf("{\"label\":\"%s\",\"name\":\"%s\",\"source_kind\":%d,\"shard_idx\":%d,\"shard\":\"%s\",\"file_offset\":%llu,"
                "\"nbytes\":%llu,\"qtype\":%d,\"basalt_kind\":%u,\"basalt_stride\":%llu,\"basalt_sub\":%llu,"
                "\"fingerprint_scope\":\"%s\",\"fingerprint_bytes\":%zu,\"sha256\":\"%s\"}\n",
                label, name.c_str(), dir.source_kind(), ti->shard_idx, shard.c_str(),
                (unsigned long long)ti->file_offset, (unsigned long long)ti->nbytes, (int)ti->qtype,
                (unsigned)ti->basalt_kind, (unsigned long long)ti->basalt_stride,
                (unsigned long long)ti->basalt_sub, full ? "full" : "prefix", hashed, sha.hex().c_str());
}

void print_mapping(const char* label, const basalt::Mapping& m, const std::string& name) {
    for (const auto& t : m.tensors) {
        if (t.name == name) {
            std::printf("{\"mapping\":\"%s\",\"name\":\"%s\",\"source\":\"%s\",\"source_shard\":%d,"
                        "\"abs_offset\":%llu,\"nbytes\":%llu,\"dims\":[", label, name.c_str(), t.source.c_str(),
                        t.shard, (unsigned long long)t.abs_offset, (unsigned long long)t.nbytes);
            for (size_t i = 0; i < t.dims.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long)t.dims[i]);
            std::printf("]}\n");
            return;
        }
    }
    std::printf("{\"mapping\":\"%s\",\"name\":\"%s\",\"present\":false}\n", label, name.c_str());
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: %s STOCK.basalt STOCK.basalt.mtp UNC_GGUF_DIR\n", argv[0]); return 2; }
    NcGgufDir side, stock, unc;
    std::string err;
    if (!side.open(argv[2], err)) { std::fprintf(stderr, "sidecar open: %s\n", err.c_str()); return 1; }
    if (!stock.open(argv[1], err)) { std::fprintf(stderr, "stock open: %s\n", err.c_str()); return 1; }
    if (!unc.open(argv[3], err)) { std::fprintf(stderr, "unc open: %s\n", err.c_str()); return 1; }
    std::printf("{\"sidecar_source_kind\":%d,\"stock_source_kind\":%d,\"unc_source_kind\":%d,"
                "\"sidecar_shards\":[\"%s\",\"%s\"],\"unc_shards\":[\"%s\",\"%s\"]}\n",
                side.source_kind(), stock.source_kind(), unc.source_kind(),
                side.shard_paths().size() > 0 ? side.shard_paths()[0].c_str() : "",
                side.shard_paths().size() > 1 ? side.shard_paths()[1].c_str() : "",
                unc.shard_paths().size() > 0 ? unc.shard_paths()[0].c_str() : "",
                unc.shard_paths().size() > 1 ? unc.shard_paths()[1].c_str() : "");
    static const char* draft_names[] = {
        "mtp_layers.0.nextn.fuse.weight",
        "mtp_layers.0.nextn.eh_proj.weight",
        "mtp_layers.0.nextn.enorm.weight",
        "mtp_layers.0.nextn.hnorm.weight",
        "mtp_layers.0.nextn.shared_head_norm.weight",
        "mtp_layers.0.attn_norm.weight",
        "mtp_layers.0.attn_q.weight",
        "mtp_layers.0.attn_k.weight",
        "mtp_layers.0.attn_v.weight",
        "mtp_layers.0.attn_output.weight",
        "mtp_layers.0.indexer.attn_q_b.weight",
        "mtp_layers.0.indexer.attn_k.weight",
        "mtp_layers.0.indexer.proj.weight",
        "mtp_layers.0.indexer.q_norm.weight",
        "mtp_layers.0.indexer.q_norm.bias",
        "mtp_layers.0.indexer.k_norm.weight",
        "mtp_layers.0.indexer.k_norm.bias",
        "mtp_layers.0.ffn_norm.weight",
        "mtp_layers.0.ffn_pre_exp_norm.weight",
        "mtp_layers.0.ffn_gate_inp.weight",
        "mtp_layers.0.exp_probs_b.bias",
        "mtp_layers.0.ffn_latent_down.weight",
        "mtp_layers.0.ffn_routed_norm.weight",
        "mtp_layers.0.ffn_latent_up.weight",
        "mtp_layers.0.ffn_up_shexp.weight",
        "mtp_layers.0.ffn_down_shexp.weight",
    };
    const auto& sm = side.basalt_mapping();
    for (const char* n : draft_names) {
        print_mapping("sidecar_v9", sm, n);
        print_tensor("sidecar_v9", side, n, true);
    }
    // Draft expert bank 28: full 512-expert up + down composite prepared fingerprint.
    {
        const std::string up = "mtp_layers.0.ffn_up_exps.weight";
        const std::string dn = "mtp_layers.0.ffn_down_exps.weight";
        print_mapping("sidecar_v9", sm, up);
        print_mapping("sidecar_v9", sm, dn);
        auto bank_hash = [&](const NcGgufDir& dir, const std::string& u, const std::string& d,
                             const char* label, const char* emit_name) {
            const GgufTensorInfo* tu = dir.find(u);
            const GgufTensorInfo* td = dir.find(d);
            if (!tu || !td) {
                std::printf("{\"label\":\"%s\",\"name\":\"%s\",\"present\":false}\n", label, emit_name); return;
            }
            const size_t piece_u = (size_t)tu->basalt_piece, piece_d = (size_t)td->basalt_piece;
            std::vector<uint8_t> bu(piece_u), bd(piece_d);
            Sha256 sha_up, sha_dn;
            bool ok = piece_u > 0 && piece_d > 0;
            for (int e = 0; e < basalt::kNumExperts && ok; ++e) {
                ok = dir.read_slice(u, (uint64_t)e * piece_u, bu.data(), piece_u, err) &&
                     dir.read_slice(d, (uint64_t)e * piece_d, bd.data(), piece_d, err);
                if (ok) { sha_up.update(bu.data(), piece_u); sha_dn.update(bd.data(), piece_d); }
            }
            std::printf("{\"label\":\"%s\",\"name\":\"%s\",\"present\":%s,"
                        "\"qtype\":%d,\"up_nbytes_per_expert\":%zu,\"down_nbytes_per_expert\":%zu,"
                        "\"up_sha256\":\"%s\",\"down_sha256\":\"%s\",\"error\":\"%s\"}\n",
                        label, emit_name, ok ? "true" : "false", (int)tu->qtype, piece_u, piece_d,
                        sha_up.hex().c_str(), sha_dn.hex().c_str(), ok ? "" : err.c_str());
        };
        bank_hash(side, up, dn, "sidecar_v9", "bank28_experts_512");
        bank_hash(stock, "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight",
                  "stock_plain_embedded", "bank28_experts_512");
    }
    // Compare unchanged pack-resolved v9 draft tensors with stock target's embedded plain block names.
    for (const char* pair : {"mtp_layers.0.exp_probs_b.bias|blk.40.exp_probs_b.bias",
                             "mtp_layers.0.ffn_gate_inp.weight|blk.40.ffn_gate_inp.weight",
                             "mtp_layers.0.indexer.attn_k.weight|blk.40.indexer.attn_k.weight"}) {
        std::string s = pair; size_t p = s.find('|'); std::string a = s.substr(0,p), b = s.substr(p+1);
        print_tensor("sidecar_v9_view", side, a, true);
        print_tensor("stock_plain_embedded", stock, b, true);
    }
    // Target-owned tensors: both targets open their own model and tokenizer separately.
    const char* target_names[] = {
        "token_embd.weight", "output.weight", "output_norm.weight",
        "blk.0.attn_norm.weight", "blk.39.ffn_norm.weight",
    };
    for (const char* n : target_names) {
        print_tensor("stock_target_owned", stock, n, false);
        print_tensor("unc_target_owned", unc, n, false);
    }
    return 0;
}
