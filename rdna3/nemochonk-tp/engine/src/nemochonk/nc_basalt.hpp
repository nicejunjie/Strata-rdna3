// engine/src/nemochonk/nc_basalt.hpp - read-only Basalt v2 (.basalt) adapter for the stock Mistral 5 pack.
//
// This file parses the pack header, meta JSON, tensor index and expert layout, validates them with
// 64-bit arithmetic and builds the explicit mapping to the tensor names the existing NemoChonk GGUF
// loaders read.  It does not modify the pack, create a second full pack, or contain kernels.
// Kernel launch code reads only the validated view built here (see nc_gguf.hpp's open_basalt()).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::nemochonk::basalt {

constexpr uint64_t kMaxMetaBytes = 64ull << 20;
constexpr uint64_t kMaxSidecarHeader = 1ull << 20;
constexpr int kNumExperts = 512;
constexpr int kNumSublayers = 72;
constexpr int kNumBlocks = 40;
constexpr int kNumMoELayers = 28;
constexpr int kExpertBankCount = 29;
constexpr uint64_t kExpertBlobBytes = 3342336ull; // [up | down]: 4096*24*17 + 768*128*17
constexpr uint64_t kExpertUpBytes = 1671168ull;   // 4096 rows x 768/32 x 17 B
constexpr uint64_t kExpertDownBytes = 1671168ull; // 768 rows x 4096/32 x 17 B
constexpr int kHidden = 3072;
constexpr int kVocab = 262144;
constexpr int kExpertHidden = 4096;
constexpr int kExpertLatent = 768;
constexpr int kGdpHeads = 24;
constexpr int kGdpSteps = 3;
constexpr int kGdpK = 128;
constexpr int kGdpV = 64;
constexpr int kDsaHeads = 16;
constexpr int kDsaHeadDim = 256;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kTopK = 2048;
constexpr int kMoeTopK = 10;
constexpr char kStockPattern[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// ---------------------------------------------------------------------------------------------------------
// Strict, bounded JSON reader for the pack's meta section (numbers are exact integers up to 2^53, floats as double).
struct Json {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json* get(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(std::string(key));
        return it == obj.end() ? nullptr : &it->second;
    }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }
    double number() const { return num; }
    int64_t i64() const { return (int64_t)num; }
    uint64_t u64() const { return (uint64_t)num; }
};

namespace detail {

class JsonParser {
public:
    JsonParser(const char* data, size_t size) : d_(data), n_(size) {}

    bool parse(Json& out, std::string& err) {
        skip_ws();
        if (!value(out, 0, err)) return false;
        skip_ws();
        if (p_ != n_) { err = "trailing bytes after meta JSON at offset " + std::to_string(p_); return false; }
        return true;
    }

private:
    const char* d_;
    size_t n_;
    size_t p_ = 0;
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (p_ < n_) {
            const unsigned char c = (unsigned char)d_[p_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p_; else break;
        }
    }
    bool literal(std::string_view s) {
        if (n_ - p_ < s.size() || std::string_view(d_ + p_, s.size()) != s) return false;
        p_ += s.size();
        return true;
    }
    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    bool hex4(uint32_t& v) {
        if (n_ - p_ < 4) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = d_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool string(std::string& out, std::string& err) {
        if (p_ >= n_ || d_[p_] != '"') { err = "expected JSON string"; return false; }
        ++p_;
        out.clear();
        while (p_ < n_) {
            const unsigned char c = (unsigned char)d_[p_++];
            if (c == '"') return true;
            if (c < 0x20) { err = "unescaped control byte in JSON string"; return false; }
            if (c != '\\') { out.push_back((char)c); continue; }
            if (p_ >= n_) { err = "truncated JSON escape"; return false; }
            const char e = d_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t u = 0;
                    if (!hex4(u)) { err = "bad \\u escape in JSON string"; return false; }
                    if (u >= 0xD800 && u <= 0xDBFF) {
                        if (n_ - p_ < 6 || d_[p_] != '\\' || d_[p_ + 1] != 'u') { err = "lone high surrogate in JSON string"; return false; }
                        p_ += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) { err = "bad surrogate pair in JSON string"; return false; }
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (u >= 0xDC00 && u <= 0xDFFF) {
                        err = "lone low surrogate in JSON string"; return false;
                    }
                    put_utf8(out, u);
                    break;
                }
                default: err = "unsupported JSON escape"; return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }
    bool number(Json& out, std::string& err) {
        const size_t start = p_;
        if (p_ < n_ && d_[p_] == '-') ++p_;
        if (p_ >= n_) { err = "truncated JSON number"; return false; }
        if (d_[p_] == '0') ++p_;
        else if (d_[p_] >= '1' && d_[p_] <= '9') { while (p_ < n_ && d_[p_] >= '0' && d_[p_] <= '9') ++p_; }
        else { err = "bad JSON number"; return false; }
        if (p_ < n_ && d_[p_] == '.') {
            ++p_;
            if (p_ >= n_ || d_[p_] < '0' || d_[p_] > '9') { err = "bad JSON fraction"; return false; }
            while (p_ < n_ && d_[p_] >= '0' && d_[p_] <= '9') ++p_;
        }
        if (p_ < n_ && (d_[p_] == 'e' || d_[p_] == 'E')) {
            ++p_;
            if (p_ < n_ && (d_[p_] == '+' || d_[p_] == '-')) ++p_;
            if (p_ >= n_ || d_[p_] < '0' || d_[p_] > '9') { err = "bad JSON exponent"; return false; }
            while (p_ < n_ && d_[p_] >= '0' && d_[p_] <= '9') ++p_;
        }
        const std::string tok(d_ + start, p_ - start);
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(tok.c_str(), &end);
        if (errno == ERANGE || !std::isfinite(v) || end != tok.c_str() + tok.size()) {
            err = "JSON number out of range: " + tok;
            return false;
        }
        out.type = Json::Type::Number;
        out.num = v;
        return true;
    }
    bool value(Json& out, int depth, std::string& err) {
        if (depth > kMaxDepth) { err = "JSON nesting too deep"; return false; }
        if (p_ >= n_) { err = "unexpected end of JSON"; return false; }
        const char c = d_[p_];
        if (c == '{') {
            ++p_;
            out.type = Json::Type::Object;
            skip_ws();
            if (p_ < n_ && d_[p_] == '}') { ++p_; return true; }
            for (;;) {
                skip_ws();
                std::string key;
                if (!string(key, err)) return false;
                if (out.obj.count(key)) { err = "duplicate JSON object key: " + key; return false; }
                skip_ws();
                if (p_ >= n_ || d_[p_] != ':') { err = "expected ':' in JSON object"; return false; }
                ++p_;
                skip_ws();
                Json v;
                if (!value(v, depth + 1, err)) return false;
                out.obj.emplace(std::move(key), std::move(v));
                skip_ws();
                if (p_ >= n_) { err = "unterminated JSON object"; return false; }
                if (d_[p_] == '}') { ++p_; return true; }
                if (d_[p_] != ',') { err = "expected ',' or '}' in JSON object"; return false; }
                ++p_;
            }
        }
        if (c == '[') {
            ++p_;
            out.type = Json::Type::Array;
            skip_ws();
            if (p_ < n_ && d_[p_] == ']') { ++p_; return true; }
            for (;;) {
                skip_ws();
                Json v;
                if (!value(v, depth + 1, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p_ >= n_) { err = "unterminated JSON array"; return false; }
                if (d_[p_] == ']') { ++p_; return true; }
                if (d_[p_] != ',') { err = "expected ',' or ']' in JSON array"; return false; }
                ++p_;
            }
        }
        if (c == '"') { out.type = Json::Type::String; return string(out.str, err); }
        if (c == 't') { if (!literal("true")) { err = "bad JSON literal"; return false; } out.type = Json::Type::Bool; out.b = true; return true; }
        if (c == 'f') { if (!literal("false")) { err = "bad JSON literal"; return false; } out.type = Json::Type::Bool; out.b = false; return true; }
        if (c == 'n') { if (!literal("null")) { err = "bad JSON literal"; return false; } out.type = Json::Type::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return number(out, err);
        err = "unexpected byte in JSON";
        return false;
    }
};

inline bool parse_json(const char* data, size_t size, Json& out, std::string& err) {
    JsonParser p(data, size);
    out = Json{};
    return p.parse(out, err);
}

} // namespace detail

struct Tensor {
    std::string name;
    std::string type_name;
    int type_id = -1;
    std::vector<uint64_t> shape; // meta order, as stored (shape[0] is the innermost/K dimension of MXFP8/BF16 matrices)
    uint64_t offset = 0;         // relative to the gguf section
    uint64_t bytes = 0;
    uint64_t abs_offset = 0;     // absolute file offset (gguf section offset + offset)
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;
};

struct Pack {
    std::string path;
    uint64_t file_size = 0;
    uint64_t gguf_off = 0, gguf_size = 0;
    uint64_t experts_off = 0, experts_size = 0;
    std::map<std::string, std::pair<uint64_t, uint64_t>> sections;
    Json meta;
    std::map<std::string, Tensor> tensors;
    std::vector<ExpertLayer> experts;

    const Json& kv() const {
        static const Json empty;
        const Json* k = meta.get("gguf_kv");
        return k ? *k : empty;
    }
};

inline bool kv_num(const Json& kv, const std::string& key, double& out) {
    const Json* v = kv.get(key);
    if (!v || !v->is_number() || !std::isfinite(v->num)) return false;
    out = v->num;
    return true;
}
inline bool kv_str(const Json& kv, const std::string& key, std::string& out) {
    const Json* v = kv.get(key);
    if (!v || !v->is_string()) return false;
    out = v->str;
    return true;
}
inline bool near_int(double v, int64_t want) {
    return std::isfinite(v) && std::fabs(v - (double)want) <= 1e-6;
}
inline bool near_float(double v, double want, double rel = 1e-5) {
    return std::isfinite(v) && std::fabs(v - want) <= rel * std::max(1.0, std::fabs(want));
}

inline bool read_file_at(const std::string& path, uint64_t off, void* dst, size_t nbytes, std::string& err) {
#ifndef _WIN32
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path + ": " + std::strerror(errno); return false; }
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { std::fclose(f); err = "seek failed in " + path; return false; }
    const size_t got = std::fread(dst, 1, nbytes, f);
    std::fclose(f);
    if (got != nbytes) { err = "short read in " + path; return false; }
    return true;
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "cannot open " + path; return false; }
    ifs.seekg((std::streamoff)off);
    ifs.read(static_cast<char*>(dst), (std::streamsize)nbytes);
    if (!ifs) { err = "short read in " + path; return false; }
    return true;
#endif
}

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

inline bool open_pack(const std::string& path, Pack& out, std::string& err) {
    namespace fs = std::filesystem;
    out = Pack{};
    out.path = path;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) { err = "Basalt pack is not a regular file: " + path; return false; }
    out.file_size = (uint64_t)fs::file_size(path, ec);
    if (ec) { err = "cannot stat Basalt pack: " + path; return false; }

    constexpr size_t kHeaderBytes = 64u << 10;
    constexpr size_t kEntryBytes = 128;
    std::vector<uint8_t> head(kHeaderBytes, 0);
    const size_t hread = (size_t)std::min<uint64_t>(out.file_size, kHeaderBytes);
    if (!read_file_at(path, 0, head.data(), hread, err)) return false;
    if (hread < 64 || std::memcmp(head.data(), "BASALTMF", 8) != 0) { err = path + ": not a BASALTMF pack"; return false; }
    uint32_t version = 0, nsections = 0;
    uint64_t table_file_bytes = 0;
    std::memcpy(&version, head.data() + 8, 4);
    std::memcpy(&nsections, head.data() + 12, 4);
    std::memcpy(&table_file_bytes, head.data() + 16, 8);
    if (version != 2) { err = path + ": unsupported Basalt version " + std::to_string(version) + " (need 2)"; return false; }
    const uint32_t max_sections = (uint32_t)((kHeaderBytes - 64) / kEntryBytes);
    if (nsections == 0 || nsections > max_sections) { err = path + ": invalid section count " + std::to_string(nsections); return false; }
    if (table_file_bytes != out.file_size) {
        err = path + ": header file_bytes " + std::to_string(table_file_bytes) + " != actual " + std::to_string(out.file_size);
        return false;
    }
    struct Range { uint64_t off, size; std::string name; };
    std::vector<Range> ranges;
    static const std::set<std::string> kKnown = {"tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
        "tokenizer/vocab.json", "experts", "experts.layout", "gguf", "meta"};
    for (uint32_t i = 0; i < nsections; ++i) {
        const uint8_t* e = head.data() + 64 + (size_t)i * kEntryBytes;
        char raw_name[65] = {};
        std::memcpy(raw_name, e, 64);
        size_t nlen = 0;
        while (nlen < 64 && raw_name[nlen]) ++nlen;
        if (nlen == 0 || nlen == 64) { err = path + ": section name is empty or not NUL-terminated"; return false; }
        const std::string name(raw_name, nlen);
        if (!kKnown.count(name)) { err = path + ": unknown section '" + name + "'"; return false; }
        if (out.sections.count(name)) { err = path + ": duplicate section '" + name + "'"; return false; }
        uint64_t off = 0, size = 0;
        std::memcpy(&off, e + 64, 8);
        std::memcpy(&size, e + 72, 8);
        if (off > out.file_size || size > out.file_size - off) {
            err = path + ": section '" + name + "' out of file bounds";
            return false;
        }
        out.sections.emplace(name, std::make_pair(off, size));
        ranges.push_back({off, size, name});
    }
    for (const char* req : {"meta", "gguf", "experts", "experts.layout"}) {
        if (!out.sections.count(req)) { err = path + ": missing required section '" + std::string(req) + "'"; return false; }
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.off < b.off; });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].off < ranges[i - 1].off + ranges[i - 1].size) {
            err = path + ": sections '" + ranges[i - 1].name + "' and '" + ranges[i].name + "' overlap";
            return false;
        }
    }
    out.gguf_off = out.sections["gguf"].first;
    out.gguf_size = out.sections["gguf"].second;
    out.experts_off = out.sections["experts"].first;
    out.experts_size = out.sections["experts"].second;
    uint64_t meta_off = out.sections["meta"].first, meta_size = out.sections["meta"].second;
    if (meta_size == 0 || meta_size > kMaxMetaBytes) { err = path + ": meta section size exceeds cap"; return false; }
    std::string meta_text((size_t)meta_size, '\0');
    if (!read_file_at(path, meta_off, meta_text.data(), (size_t)meta_size, err)) return false;
    if (!detail::parse_json(meta_text.data(), meta_text.size(), out.meta, err)) { err = path + ": malformed meta JSON: " + err; return false; }
    meta_text.clear(); meta_text.shrink_to_fit();
    if (!out.meta.is_object()) { err = path + ": meta root is not an object"; return false; }
    {
        std::string format, arch;
        double ver = 0;
        if (!kv_str(out.meta, "format", format) || format != "basalt") { err = path + ": meta.format is not basalt"; return false; }
        if (!kv_num(out.meta, "version", ver) || !near_int(ver, 2)) { err = path + ": meta.version is not 2"; return false; }
        if (!kv_str(out.meta, "arch", arch) || arch != "mistral5") { err = path + ": unsupported architecture '" + arch + "'"; return false; }
    }
    const Json* kv = out.meta.get("gguf_kv");
    const Json* tj = out.meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) { err = path + ": meta lacks gguf_kv/tensors objects"; return false; }

    // Exact stock geometry.  Any other architecture or geometry fails closed.
    struct IntReq { const char* key; int64_t want; };
    static const IntReq ints[] = {
        {"mistral5.block_count", 72}, {"mistral5.embedding_length", kHidden}, {"mistral5.feed_forward_length", 12288},
        {"mistral5.vocab_size", kVocab}, {"mistral5.context_length", 1048576}, {"mistral5.attention.head_count", kDsaHeads},
        {"mistral5.attention.head_count_kv", 1}, {"mistral5.attention.key_length", kDsaHeadDim},
        {"mistral5.attention.indexer.head_count", kIdxHeads}, {"mistral5.attention.indexer.key_length", kIdxDim},
        {"mistral5.attention.indexer.top_k", kTopK}, {"mistral5.gdp.head_count", kGdpHeads},
        {"mistral5.gdp.key_length", kGdpK}, {"mistral5.gdp.value_length", kGdpV}, {"mistral5.gdp.householder_count", kGdpSteps},
        {"mistral5.gdp.conv_kernel", 4}, {"mistral5.residual.stream_count", 3}, {"mistral5.expert_count", kNumExperts},
        {"mistral5.expert_used_count", kMoeTopK}, {"mistral5.expert_shared_count", 1},
        {"mistral5.expert_feed_forward_length", kExpertHidden}, {"mistral5.expert_latent_length", kExpertLatent},
        {"mistral5.expert_layer_count", kNumMoELayers}, {"mistral5.activation_clamp", 16},
        {"mistral5.nextn_predict_layers", 1}, {"mistral5.nextn_depth", 3},
    };
    for (const auto& r : ints) {
        double v = 0;
        if (!kv_num(*kv, r.key, v) || !near_int(v, r.want)) {
            err = path + ": unsupported/missing metadata " + r.key;
            return false;
        }
    }
    struct FloatReq { const char* key; double want; };
    static const FloatReq floats[] = {
        {"mistral5.attention.layer_norm_rms_epsilon", 1e-5}, {"mistral5.attention.indexer.layer_norm_epsilon", 1e-6},
        {"mistral5.residual.max_forget", 0.1}, {"mistral5.expert_weights_scale", 3.16},
    };
    for (const auto& r : floats) {
        double v = 0;
        if (!kv_num(*kv, r.key, v) || !near_float(v, r.want, 1e-4)) {
            err = path + ": unsupported/missing metadata " + r.key;
            return false;
        }
    }
    std::string pattern;
    if (!kv_str(*kv, "mistral5.layer_pattern", pattern) || pattern != kStockPattern) {
        err = path + ": unsupported mistral5.layer_pattern (want stock 72-sublayer pattern)";
        return false;
    }
    // Tokenizer arrays required by the native Tekken reader.
    const Json* toks = kv->get("tokenizer.ggml.tokens");
    const Json* types = kv->get("tokenizer.ggml.token_type");
    if (!toks || !toks->is_array() || (int64_t)toks->arr.size() != kVocab) {
        err = path + ": tokenizer.ggml.tokens must have exactly 262144 entries";
        return false;
    }
    if (!types || !types->is_array() || (int64_t)types->arr.size() != kVocab) {
        err = path + ": tokenizer.ggml.token_type must have exactly 262144 entries";
        return false;
    }
    for (int i = 0; i < kVocab; ++i) {
        if (!toks->arr[(size_t)i].is_string() || !types->arr[(size_t)i].is_number()) {
            err = path + ": malformed tokenizer token/type at id " + std::to_string(i);
            return false;
        }
    }

    // Tensors: validate type ids, shapes, byte sizes, bounds and non-overlap (including skipped vision tensors).
    if (tj->obj.empty() || tj->obj.size() > 8192) { err = path + ": implausible tensor table size"; return false; }
    struct Tmp { uint64_t lo, hi; std::string name; };
    std::vector<Tmp> tranges;
    tranges.reserve(tj->obj.size());
    for (const auto& [name, t] : tj->obj) {
        if (!t.is_object()) { err = path + ": tensor " + name + " metadata is not an object"; return false; }
        Tensor d;
        d.name = name;
        if (!kv_str(t, "type", d.type_name)) {
            err = path + ": tensor " + name + " has invalid type";
            return false;
        }
        {
            const Json* tid = t.get("type_id");
            if (!tid || !tid->is_number() || !std::isfinite(tid->num) || tid->num < 0 || tid->num > 1000 ||
                std::floor(tid->num) != tid->num) {
                err = path + ": tensor " + name + " has invalid type_id";
                return false;
            }
            d.type_id = (int)tid->num;
        }
        if (d.type_name == "F32" && d.type_id == 0) {}
        else if (d.type_name == "BF16" && d.type_id == 30) {}
        else if (d.type_name == "MXFP8" && d.type_id == 46) {}
        else { err = path + ": tensor " + name + " has inconsistent type '" + d.type_name + "' id " + std::to_string(d.type_id); return false; }
        const Json* sh = t.get("shape");
        if (!sh || !sh->is_array() || sh->arr.empty() || sh->arr.size() > 8) { err = path + ": tensor " + name + " has invalid shape"; return false; }
        uint64_t elems = 1;
        for (const Json& dd : sh->arr) {
            if (!dd.is_number() || dd.num <= 0 || dd.num > 1e12 || std::floor(dd.num) != dd.num) {
                err = path + ": tensor " + name + " has non-integer/zero shape dimension";
                return false;
            }
            const uint64_t dim = dd.u64();
            if (elems > UINT64_MAX / dim) { err = path + ": tensor " + name + " element count overflows 64-bit"; return false; }
            elems *= dim;
            d.shape.push_back(dim);
        }
        double off_d = 0, bytes_d = 0;
        if (!kv_num(t, "offset", off_d) || !kv_num(t, "bytes", bytes_d) || off_d < 0 || bytes_d <= 0 ||
            off_d > 9e15 || bytes_d > 9e15 || std::floor(off_d) != off_d || std::floor(bytes_d) != bytes_d) {
            err = path + ": tensor " + name + " has invalid offset/bytes";
            return false;
        }
        d.offset = (uint64_t)off_d;
        d.bytes = (uint64_t)bytes_d;
        uint64_t expected = 0;
        if (d.type_id == 0) {
            if (elems > UINT64_MAX / 4) { err = path + ": F32 byte count overflow for " + name; return false; }
            expected = elems * 4;
        } else if (d.type_id == 30) {
            if (elems > UINT64_MAX / 2) { err = path + ": BF16 byte count overflow for " + name; return false; }
            expected = elems * 2;
        } else {
            if (d.shape.size() != 2 || d.shape[0] % 128 != 0 || d.shape[1] % 16 != 0) {
                err = path + ": MXFP8 tensor " + name + " has unsupported shape/orientation";
                return false;
            }
            const uint64_t rows = d.shape[1];
            const uint64_t blocks_per_row = d.shape[0] / 128;
            // bytes = rows * blocks_per_row * 132; keep every product 64-bit checked.
            if (blocks_per_row > UINT64_MAX / 132 || rows > UINT64_MAX / (blocks_per_row * 132)) {
                err = path + ": MXFP8 byte count overflow for " + name;
                return false;
            }
            expected = rows * blocks_per_row * 132;
        }
        if (expected != d.bytes) {
            err = path + ": tensor " + name + " byte count " + std::to_string(d.bytes) + " != expected " + std::to_string(expected);
            return false;
        }
        if (d.offset > out.gguf_size || d.bytes > out.gguf_size - d.offset) {
            err = path + ": tensor " + name + " range lies outside gguf section";
            return false;
        }
        if (out.gguf_off > UINT64_MAX - d.offset) { err = path + ": tensor " + name + " file offset overflow"; return false; }
        d.abs_offset = out.gguf_off + d.offset;
        tranges.push_back({d.offset, d.offset + d.bytes, name});
        out.tensors.emplace(name, std::move(d));
    }
    std::sort(tranges.begin(), tranges.end(), [](const Tmp& a, const Tmp& b) { return a.lo < b.lo; });
    for (size_t i = 1; i < tranges.size(); ++i) {
        if (tranges[i].lo < tranges[i - 1].hi) {
            err = path + ": tensor ranges overlap: '" + tranges[i - 1].name + "' and '" + tranges[i].name + "'";
            return false;
        }
    }

    // experts.layout: exactly 29 banks of 512 MXFP4 experts, [up | down], 3,342,336 B each.
    uint64_t layout_off = out.sections["experts.layout"].first, layout_size = out.sections["experts.layout"].second;
    if (layout_size == 0 || layout_size > (1u << 20)) { err = path + ": experts.layout size is invalid"; return false; }
    std::string text((size_t)layout_size, '\0');
    if (!read_file_at(path, layout_off, text.data(), (size_t)layout_size, err)) return false;
    out.experts.assign(kExpertBankCount, ExpertLayer{});
    std::vector<bool> seen(kExpertBankCount, false);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        long long layer = -1, gu = -1, dt = -1;
        unsigned long long off = 0, bytes = 0;
        if (std::sscanf(line.c_str(), "%lld %lld %lld %llu %llu", &layer, &gu, &dt, &off, &bytes) != 5 ||
            layer < 0 || layer >= kExpertBankCount || seen[(size_t)layer] || gu != 39 || dt != 39 ||
            off > out.experts_size || bytes != kExpertBlobBytes) {
            err = path + ": malformed experts.layout line: '" + line + "'";
            return false;
        }
        seen[(size_t)layer] = true;
        out.experts[(size_t)layer] = {(int)gu, (int)dt, (uint64_t)off, (uint64_t)bytes};
    }
    for (int l = 0; l < kExpertBankCount; ++l) {
        if (!seen[(size_t)l]) { err = path + ": experts.layout missing bank " + std::to_string(l); return false; }
        const auto& e = out.experts[(size_t)l];
        if (e.offset > out.experts_size || kNumExperts * kExpertBlobBytes > out.experts_size - e.offset) {
            err = path + ": expert bank " + std::to_string(l) + " exceeds experts section";
            return false;
        }
    }
    {
        std::vector<std::pair<uint64_t, uint64_t>> banks;
        for (const auto& e : out.experts) banks.push_back({e.offset, e.offset + kNumExperts * kExpertBlobBytes});
        std::sort(banks.begin(), banks.end());
        for (size_t i = 1; i < banks.size(); ++i) {
            if (banks[i].first < banks[i - 1].second) { err = path + ": expert banks overlap"; return false; }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// Explicit mapping to the GGUF-view tensor names read by nc_engine_tp.inc / nc_engine.cu.
// Kinds tell nc_gguf.hpp how to read the virtual payload.
enum class VKind : uint8_t {
    RawF32 = 0,     // direct F32 bytes
    RawBF16 = 1,    // direct BF16 bytes
    Mxfp8 = 2,      // Basalt MXFP8 blocks -> Strata FP8_B32 block-32 layout for host dequant
    ExpertUp = 3,   // one of 512 [I=4096, K=768] type-39 experts gathered from a [up|down] blob
    ExpertDown = 4, // one of 512 [rows=768, K=4096] type-39 experts gathered from a [up|down] blob
    Diag3 = 5,      // (legacy) 3-element retain vector -> diagonal 3x3 matrix
    PrebakeSigmoid = 6,    // hyper-connection read logits -> sigmoid(logit) (GGUF prebaked convention)
    PrebakeWrite2 = 7,     // write logits -> 2*sigmoid(logit)
    PrebakeRetainDiag = 8, // retain logits -> diagonal 3x3 of 1 - max_forget + max_forget*sigmoid(logit)
    PrebakeNegExpA = 9,    // gdp A_log -> -exp(A_log) (GGUF prebaked convention)
    // Basalt stores GDP K/V/beta/conv channels head-outer ([head][step]); the existing
    // NemoChonk GGUF loaders read householder-outer ([step][head]).  These kinds perform
    // the lossless row/channel permutation so the proven GGUF TP/EP path is used.
    Mxfp8GdpK = 10,
    Mxfp8GdpV = 11,
    Bf16GdpBeta = 12,
    F32GdpConv = 13,
};

struct VirtualTensor {
    std::string name;         // GGUF-view name
    std::string source;       // pack/sidecar tensor name, or synthetic description
    VKind kind = VKind::RawF32;
    uint32_t gguf_type = 0;   // GGUF type id presented to existing loader (0 F32, 30 BF16, 39 MXFP4, 1 FP8_B32 internal)
    std::vector<int64_t> dims; // GGUF order
    uint64_t nbytes = 0;
    int shard = 0;
    uint64_t abs_offset = 0;
    uint64_t stride = 0;      // expert blob stride
    uint64_t sub = 0;         // expert up/down sub-offset
    uint64_t piece = 0;       // raw bytes of one expert tensor
};

struct OverlayEntry {
    std::string name;
    uint64_t offset = 0; // relative to data start
    uint64_t bytes = 0;
    uint64_t abs_offset = 0;
};

struct Overlay {
    std::string path;
    uint64_t file_size = 0;
    uint64_t data_start = 0;
    std::map<std::string, OverlayEntry> entries;
};

inline bool parse_overlay(const std::string& path, Overlay& out, std::string& err) {
    namespace fs = std::filesystem;
    out = Overlay{};
    out.path = path;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) { err = "MTP sidecar is not a regular file: " + path; return false; }
    out.file_size = (uint64_t)fs::file_size(path, ec);
    if (ec || out.file_size < 8) { err = "cannot stat MTP sidecar: " + path; return false; }
    uint8_t lenb[8];
    if (!read_file_at(path, 0, lenb, 8, err)) return false;
    uint64_t hlen = 0;
    std::memcpy(&hlen, lenb, 8);
    if (hlen == 0 || hlen > kMaxSidecarHeader || hlen > out.file_size - 8) { err = path + ": invalid MTP header length"; return false; }
    out.data_start = 8 + hlen;
    std::string header((size_t)hlen, '\0');
    if (!read_file_at(path, 8, header.data(), (size_t)hlen, err)) return false;
    Json root;
    if (!detail::parse_json(header.data(), header.size(), root, err) || !root.is_object()) {
        err = path + ": malformed MTP header JSON: " + err;
        return false;
    }
    struct Tmp { uint64_t lo, hi; std::string name; };
    std::vector<Tmp> rs;
    for (const auto& [name, v] : root.obj) {
        if (name.empty() || !v.is_array() || v.arr.size() != 2 || !v.arr[0].is_number() || !v.arr[1].is_number()) {
            err = path + ": malformed MTP entry '" + name + "'";
            return false;
        }
        const double od = v.arr[0].num, bd = v.arr[1].num;
        if (od < 0 || bd < 0 || od > 9e15 || bd > 9e15 || std::floor(od) != od || std::floor(bd) != bd) {
            err = path + ": invalid offset/bytes in MTP entry '" + name + "'";
            return false;
        }
        OverlayEntry e;
        e.name = name;
        e.offset = (uint64_t)od;
        e.bytes = (uint64_t)bd;
        if (e.offset > out.file_size - out.data_start || e.bytes > out.file_size - out.data_start - e.offset) {
            err = path + ": MTP entry '" + name + "' lies outside sidecar";
            return false;
        }
        e.abs_offset = out.data_start + e.offset;
        rs.push_back({e.offset, e.offset + e.bytes, name});
        out.entries.emplace(name, std::move(e));
    }
    std::sort(rs.begin(), rs.end(), [](const Tmp& a, const Tmp& b) { return a.lo < b.lo; });
    for (size_t i = 1; i < rs.size(); ++i) {
        if (rs[i].lo < rs[i - 1].hi) { err = path + ": overlapping MTP entries '" + rs[i - 1].name + "' and '" + rs[i].name + "'"; return false; }
    }
    return true;
}

struct Mapping {
    std::vector<VirtualTensor> tensors;
    std::vector<std::string> skipped_vision;
    std::vector<int> block_mixer_sublayer;
    std::vector<int> block_moe_idx;
    std::vector<int> block_dense_sublayer;
    std::vector<int> block_kind; // 0 GDP, 1 DSA
    std::string summary;
};

namespace detail {

inline bool check_tensor(const Pack& p, const std::string& name, int want_type,
                         const std::vector<uint64_t>& want_shape, const std::string& ctx, std::string& err) {
    auto it = p.tensors.find(name);
    if (it == p.tensors.end()) { err = ctx + ": missing Basalt tensor " + name; return false; }
    const Tensor& t = it->second;
    if (t.type_id != want_type) {
        err = ctx + ": tensor " + name + " has type " + t.type_name + " id " + std::to_string(t.type_id) +
              ", expected " + std::to_string(want_type);
        return false;
    }
    if (t.shape != want_shape) {
        err = ctx + ": tensor " + name + " has an unexpected shape (dims/stored orientation mismatch)";
        return false;
    }
    return true;
}

struct Builder {
    Mapping& m;
    const Pack& base;
    const Overlay* overlay = nullptr;
    int overlay_shard = 0;
    std::set<std::string> used;
    std::set<std::string> used_overlay;
    std::string err;

    Builder(Mapping& mm, const Pack& p, const Overlay* ov, int ov_shard)
        : m(mm), base(p), overlay(ov), overlay_shard(ov_shard) {}

    bool fail(const std::string& why) { if (err.empty()) err = why; return false; }

    bool raw(const std::string& gguf_name, const std::string& src, VKind kind, uint32_t gtype,
             const std::vector<uint64_t>& stored_shape, const std::vector<int64_t>& dims,
             uint64_t nbytes, uint64_t src_row_off = 0, uint64_t src_row_bytes = 0) {
        // src_row_off is in rows of the original tensor; virtual bytes start at that row.
        auto it = base.tensors.find(src);
        if (it == base.tensors.end()) return fail("missing Basalt tensor " + src + " for " + gguf_name);
        const Tensor& t = it->second;
        used.insert(src);
        VirtualTensor v;
        v.name = gguf_name;
        v.source = src;
        v.kind = kind;
        v.gguf_type = gtype;
        v.dims = dims;
        v.nbytes = nbytes;
        v.shard = 0;
        v.abs_offset = t.abs_offset + src_row_off * src_row_bytes;
        if (overlay) {
            auto oit = overlay->entries.find(src);
            if (oit != overlay->entries.end()) {
                if (src_row_off != 0 || oit->second.bytes != nbytes) {
                    return fail(overlay->path + ": overlaid tensor " + src + " has an unexpected size");
                }
                v.shard = overlay_shard;
                v.abs_offset = oit->second.abs_offset;
                used_overlay.insert(src);
            }
        }
        // Verify source type/shape compatibility for the row slice.
        (void)stored_shape;
        m.tensors.push_back(std::move(v));
        return true;
    }

    bool raw_full(const std::string& gguf_name, const std::string& src, int want_type,
                  const std::vector<uint64_t>& want_shape, const std::vector<int64_t>& dims, std::string& e,
                  VKind kind_override = VKind::RawF32) {
        if (!check_tensor(base, src, want_type, want_shape, gguf_name, e)) return false;
        const Tensor& t = base.tensors.at(src);
        if (dims.size() >= 1) {
            uint64_t prod = 1;
            for (int64_t d : dims) {
                if (d <= 0 || prod > UINT64_MAX / (uint64_t)d) return fail("dimension overflow for " + gguf_name);
                prod *= (uint64_t)d;
            }
            if (prod * (want_type == 0 ? 4ull : 2ull) != t.bytes) return fail("dimension/bytes mismatch for " + gguf_name);
        }
        VKind k = kind_override == VKind::RawF32 ? (want_type == 0 ? VKind::RawF32 : VKind::RawBF16) : kind_override;
        uint32_t gt = want_type == 0 ? 0u : 30u;
        return raw(gguf_name, src, k, gt, want_shape, dims, t.bytes, 0, 0);
    }

    bool mxfp8(const std::string& gguf_name, const std::string& src, int64_t rows, int64_t K,
               uint64_t row_off = 0, int64_t slice_rows = -1, VKind kind = VKind::Mxfp8) {
        auto it = base.tensors.find(src);
        if (it == base.tensors.end()) return fail("missing Basalt tensor " + src + " for " + gguf_name);
        const Tensor& t = it->second;
        if (t.type_id != 46 || t.shape.size() != 2) return fail("tensor " + src + " is not MXFP8 2-D for " + gguf_name);
        if ((int64_t)t.shape[0] != K || (int64_t)t.shape[1] != rows) {
            return fail("tensor " + src + " shape does not match mapped rows/K for " + gguf_name);
        }
        if (K % 128 || rows % 16 || row_off > (uint64_t)rows) return fail("bad MXFP8 slice for " + gguf_name);
        if (slice_rows < 0) slice_rows = rows;
        if (row_off + (uint64_t)slice_rows > (uint64_t)rows) return fail("MXFP8 row slice out of bounds for " + gguf_name);
        const uint64_t row_bytes = (uint64_t)(K / 128) * 132ull;
        const uint64_t nb = (uint64_t)slice_rows * row_bytes;
        used.insert(src);
        VirtualTensor v;
        v.name = gguf_name;
        v.source = src;
        v.kind = kind;
        v.gguf_type = 1; // internal marker: FP8_B32-compatible row bytes (K/32*33 == K/128*132)
        v.dims = {K, slice_rows};
        v.nbytes = nb;
        v.shard = 0;
        v.abs_offset = t.abs_offset + row_off * row_bytes;
        if (overlay) {
            auto oit = overlay->entries.find(src);
            if (oit != overlay->entries.end()) {
                if (oit->second.bytes != t.bytes) {
                    return fail(overlay->path + ": overlaid tensor " + src + " byte size differs from base pack");
                }
                v.shard = overlay_shard;
                v.abs_offset = oit->second.abs_offset + row_off * row_bytes;
                used_overlay.insert(src);
            }
        }
        m.tensors.push_back(std::move(v));
        return true;
    }

    bool bf16_slice(const std::string& gguf_name, const std::string& src, int64_t K, int64_t rows_total,
                    int64_t row_off, int64_t slice_rows, VKind kind = VKind::RawBF16) {
        auto it = base.tensors.find(src);
        if (it == base.tensors.end()) return fail("missing Basalt tensor " + src + " for " + gguf_name);
        const Tensor& t = it->second;
        if (t.type_id != 30 || t.shape.size() != 2 || (int64_t)t.shape[0] != K || (int64_t)t.shape[1] != rows_total) {
            return fail("tensor " + src + " is not the expected BF16 matrix for " + gguf_name);
        }
        if (row_off < 0 || slice_rows <= 0 || row_off + slice_rows > rows_total) return fail("BF16 slice out of bounds for " + gguf_name);
        const uint64_t row_bytes = (uint64_t)K * 2ull;
        const uint64_t nb = (uint64_t)slice_rows * row_bytes;
        used.insert(src);
        VirtualTensor v;
        v.name = gguf_name;
        v.source = src;
        v.kind = kind;
        v.gguf_type = 30;
        v.dims = {K, slice_rows};
        v.nbytes = nb;
        v.shard = 0;
        v.abs_offset = t.abs_offset + (uint64_t)row_off * row_bytes;
        if (overlay) {
            auto oit = overlay->entries.find(src);
            if (oit != overlay->entries.end()) {
                if (oit->second.bytes != t.bytes) {
                    return fail(overlay->path + ": overlaid tensor " + src + " byte size differs from base pack");
                }
                v.shard = overlay_shard;
                v.abs_offset = oit->second.abs_offset + (uint64_t)row_off * row_bytes;
                used_overlay.insert(src);
            }
        }
        m.tensors.push_back(std::move(v));
        return true;
    }

    bool prebake(const std::string& gguf_name, const std::string& src, VKind kind,
                 const std::vector<uint64_t>& want_shape, const std::vector<int64_t>& dims, uint64_t nbytes) {
        auto it = base.tensors.find(src);
        if (it == base.tensors.end()) return fail("missing Basalt prebake tensor " + src + " for " + gguf_name);
        const Tensor& t = it->second;
        if (t.type_id != 0 || t.shape != want_shape) return fail("tensor " + src + " is not the expected F32 prebake source");
        used.insert(src);
        VirtualTensor v;
        v.name = gguf_name;
        v.source = src;
        v.kind = kind;
        v.gguf_type = 0;
        v.dims = dims;
        v.nbytes = nbytes;
        v.shard = 0;
        v.abs_offset = t.abs_offset;
        if (overlay) {
            auto oit = overlay->entries.find(src);
            if (oit != overlay->entries.end()) return fail("prebaked tensor " + src + " cannot be overlaid");
        }
        m.tensors.push_back(std::move(v));
        return true;
    }

    bool experts(const std::string& up_name, const std::string& down_name, int bank) {
        if (bank < 0 || bank >= (int)base.experts.size()) return fail("expert bank out of range");
        const ExpertLayer& el = base.experts[(size_t)bank];
        const int64_t up_rows = kExpertHidden, up_K = kExpertLatent;
        const int64_t dn_rows = kExpertLatent, dn_K = kExpertHidden;
        const uint64_t up_piece = (uint64_t)up_rows * (uint64_t)(up_K / 32) * 17ull;
        const uint64_t dn_piece = (uint64_t)dn_rows * (uint64_t)(dn_K / 32) * 17ull;
        if (up_piece != kExpertUpBytes || dn_piece != kExpertDownBytes || up_piece + dn_piece != el.blob_bytes) {
            return fail("expert bank " + std::to_string(bank) + " has inconsistent MXFP4 up/down sizes");
        }
        if (el.gu_type != 39 || el.d_type != 39) return fail("expert bank " + std::to_string(bank) + " is not type 39");
        const uint64_t bank_off = base.experts_off + el.offset;
        if (bank_off > base.file_size || kNumExperts * el.blob_bytes > base.experts_size - el.offset || kNumExperts * el.blob_bytes > base.file_size - bank_off) {
            return fail("expert bank " + std::to_string(bank) + " out of bounds");
        }
        auto add = [&](const std::string& gname, VKind kind, uint32_t gtype, const std::vector<int64_t>& dims,
                       uint64_t piece, uint64_t sub) -> bool {
            VirtualTensor v;
            v.name = gname;
            v.source = "experts.layout[" + std::to_string(bank) + "]";
            v.kind = kind;
            v.gguf_type = gtype;
            v.dims = dims;
            v.nbytes = (uint64_t)kNumExperts * piece;
            v.shard = 0;
            v.abs_offset = bank_off;
            v.stride = el.blob_bytes;
            v.sub = sub;
            v.piece = piece;
            m.tensors.push_back(std::move(v));
            return true;
        };
        if (!add(up_name, VKind::ExpertUp, 39, {up_K, up_rows, kNumExperts}, up_piece, 0)) return false;
        if (!add(down_name, VKind::ExpertDown, 39, {dn_K, dn_rows, kNumExperts}, dn_piece, up_piece)) return false;
        return true;
    }
};

} // namespace detail

// Build the GGUF-view mapping for the stock target (including the pack's own plain MTP block under
// "blk.40.*" so --mtp 1 without an external sidecar loads it through the embedded-MTP path).
inline bool build_target_mapping(const Pack& pack, Mapping& m, std::string& err) {
    m = Mapping{};
    detail::Builder b(m, pack, nullptr, 0);
    auto fail = [&](const std::string& s) { err = s; return false; };

    // Parse the 72-sublayer pattern: each mixer (M/*) may be followed by E (MoE) or - (dense FFN attached to it).
    const std::string pat = kStockPattern;
    int moe = 0, dense = 0, gdp = 0, dsa = 0;
    for (size_t i = 0; i < pat.size();) {
        const char c = pat[i];
        if (c != 'M' && c != '*') return fail(std::string("layer pattern has unexpected sublayer at ") + std::to_string(i));
        int mixer_sub = (int)i;
        ++i;
        int moe_idx = -1, dense_sub = -1, kind = c == 'M' ? 0 : 1;
        if (i < pat.size() && pat[i] == 'E') { moe_idx = moe++; ++i; }
        else if (i < pat.size() && pat[i] == '-') { dense_sub = (int)i; ++dense; ++i; }
        const int blk = (int)m.block_mixer_sublayer.size();
        m.block_mixer_sublayer.push_back(mixer_sub);
        m.block_moe_idx.push_back(moe_idx);
        m.block_dense_sublayer.push_back(dense_sub);
        m.block_kind.push_back(kind);
        if (kind == 0) ++gdp; else ++dsa;

        const std::string mp = "blk." + std::to_string(mixer_sub) + ".";
        const std::string gp = "blk." + std::to_string(blk) + ".";
        if (!b.raw_full(gp + "attn_norm.weight", mp + "attn_norm", 0, {kHidden}, {kHidden}, err)) return false;
        if (!b.prebake(gp + "hc_attn_read.weight", mp + "attn_read", VKind::PrebakeSigmoid, {3}, {3}, 12)) { err = b.err; return false; }
        if (!b.prebake(gp + "hc_attn_write.weight", mp + "attn_write", VKind::PrebakeWrite2, {3}, {3}, 12)) { err = b.err; return false; }
        if (!b.prebake(gp + "hc_attn_mix.weight", mp + "attn_retain", VKind::PrebakeRetainDiag, {3}, {3, 3}, 36)) { err = b.err; return false; }

        if (kind == 0) {
            const int64_t dq = (int64_t)kGdpHeads * kGdpK;             // 3072
            const int64_t dk = (int64_t)kGdpHeads * kGdpSteps * kGdpK; // 9216
            const int64_t dv = (int64_t)kGdpHeads * kGdpSteps * kGdpV; // 4608
            const int64_t dg = (int64_t)kGdpHeads * kGdpV;             // 1536
            const int64_t in_rows = dq + dk + dv + dg;                 // 18432
            if (!b.mxfp8(gp + "attn_q.weight", mp + "gdp_in", in_rows, kHidden, 0, dq)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_k.weight", mp + "gdp_in", in_rows, kHidden, (uint64_t)dq, dk, VKind::Mxfp8GdpK)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_v.weight", mp + "gdp_in", in_rows, kHidden, (uint64_t)(dq + dk), dv, VKind::Mxfp8GdpV)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_gate.weight", mp + "gdp_in", in_rows, kHidden, (uint64_t)(dq + dk + dv), dg)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_output.weight", mp + "gdp_out", (int64_t)kHidden, dg)) { err = b.err; return false; }
            if (!b.bf16_slice(gp + "ssm_alpha.weight", mp + "gdp_ab", kHidden, kGdpHeads * (1 + kGdpSteps), 0, kGdpHeads)) { err = b.err; return false; }
            if (!b.bf16_slice(gp + "ssm_beta.weight", mp + "gdp_ab", kHidden, kGdpHeads * (1 + kGdpSteps), kGdpHeads, kGdpHeads * kGdpSteps, VKind::Bf16GdpBeta)) { err = b.err; return false; }
            if (!b.raw_full(gp + "ssm_conv1d.weight", mp + "gdp_conv", 0, {4, 16896}, {4, 16896}, err, VKind::F32GdpConv)) return false;
            if (!b.prebake(gp + "ssm_a.weight", mp + "gdp_a_log", VKind::PrebakeNegExpA, {(uint64_t)kGdpHeads}, {kGdpHeads}, 96)) { err = b.err; return false; }
            if (!b.raw_full(gp + "ssm_dt.bias", mp + "gdp_dt_bias", 0, {(uint64_t)kGdpHeads}, {kGdpHeads}, err)) return false;
            if (!b.raw_full(gp + "ssm_norm.weight", mp + "gdp_norm", 0, {1536}, {1536}, err)) return false;
        } else {
            const int64_t qd = (int64_t)kDsaHeads * kDsaHeadDim; // 4096
            const int64_t kv = kDsaHeadDim;                      // 256
            const int64_t qkv_rows = qd + 2 * kv;                // 4608
            if (!b.mxfp8(gp + "attn_q.weight", mp + "attn_qkv", qkv_rows, kHidden, 0, qd)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_k.weight", mp + "attn_qkv", qkv_rows, kHidden, (uint64_t)qd, kv)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_v.weight", mp + "attn_qkv", qkv_rows, kHidden, (uint64_t)(qd + kv), kv)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "attn_output.weight", mp + "attn_out", (int64_t)kHidden, qd)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "indexer.attn_q_b.weight", mp + "idx_q", (int64_t)kIdxHeads * kIdxDim, kHidden)) { err = b.err; return false; }
            // idx_kw is BF16 [K=3072, 144 rows]: rows 0..127 are the indexer key matrix, rows 128..131 its 4 head weights;
            // rows 132..143 are padding and must not be consumed as text weights.
            if (!b.bf16_slice(gp + "indexer.attn_k.weight", mp + "idx_kw", kHidden, 144, 0, kIdxDim)) { err = b.err; return false; }
            if (!b.bf16_slice(gp + "indexer.proj.weight", mp + "idx_kw", kHidden, 144, kIdxDim, kIdxHeads)) { err = b.err; return false; }
            if (!b.raw_full(gp + "indexer.q_norm.weight", mp + "idx_q_norm", 0, {kHidden}, {kHidden}, err)) return false;
            if (!b.raw_full(gp + "indexer.q_norm.bias", mp + "idx_q_norm_b", 0, {kHidden}, {kHidden}, err)) return false;
            if (!b.raw_full(gp + "indexer.k_norm.weight", mp + "idx_k_norm", 0, {kIdxDim}, {kIdxDim}, err)) return false;
            if (!b.raw_full(gp + "indexer.k_norm.bias", mp + "idx_k_norm_b", 0, {kIdxDim}, {kIdxDim}, err)) return false;
        }

        if (dense_sub >= 0) {
            const std::string fp = "blk." + std::to_string(dense_sub) + ".";
            if (!b.raw_full(gp + "ffn_norm.weight", fp + "ffn_norm", 0, {kHidden}, {kHidden}, err)) return false;
            if (!b.prebake(gp + "hc_ffn_read.weight", fp + "ffn_read", VKind::PrebakeSigmoid, {3}, {3}, 12)) { err = b.err; return false; }
            if (!b.prebake(gp + "hc_ffn_write.weight", fp + "ffn_write", VKind::PrebakeWrite2, {3}, {3}, 12)) { err = b.err; return false; }
            if (!b.prebake(gp + "hc_ffn_mix.weight", fp + "ffn_retain", VKind::PrebakeRetainDiag, {3}, {3, 3}, 36)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "ffn_up.weight", fp + "ffn_up", 12288, kHidden)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "ffn_down.weight", fp + "ffn_down", kHidden, 12288)) { err = b.err; return false; }
        } else if (moe_idx >= 0) {
            if (!b.raw_full(gp + "ffn_norm.weight", mp + "ffn_norm", 0, {kHidden}, {kHidden}, err)) return false;
            if (!b.prebake(gp + "hc_ffn_read.weight", mp + "ffn_read", VKind::PrebakeSigmoid, {3}, {3}, 12)) { err = b.err; return false; }
            if (!b.prebake(gp + "hc_ffn_write.weight", mp + "ffn_write", VKind::PrebakeWrite2, {3}, {3}, 12)) { err = b.err; return false; }
            if (!b.prebake(gp + "hc_ffn_mix.weight", mp + "ffn_retain", VKind::PrebakeRetainDiag, {3}, {3, 3}, 36)) { err = b.err; return false; }
            if (!b.prebake(gp + "hc_moe_read.weight", mp + "moe_read", VKind::PrebakeSigmoid, {3}, {3}, 12)) { err = b.err; return false; }
            if (!b.raw_full(gp + "ffn_pre_exp_norm.weight", mp + "moe_norm", 0, {kHidden}, {kHidden}, err)) return false;
            if (!b.raw_full(gp + "ffn_gate_inp.weight", mp + "moe_router", 30, {kHidden, 512}, {kHidden, 512}, err)) return false;
            if (!b.raw_full(gp + "exp_probs_b.bias", mp + "moe_router_bias", 0, {512}, {512}, err)) return false;
            if (!b.raw_full(gp + "ffn_latent_down.weight", mp + "moe_lat_down", 30, {kHidden, kExpertLatent}, {kHidden, kExpertLatent}, err)) return false;
            if (!b.raw_full(gp + "ffn_routed_norm.weight", mp + "moe_lat_norm", 0, {kExpertLatent}, {kExpertLatent}, err)) return false;
            if (!b.raw_full(gp + "ffn_latent_up.weight", mp + "moe_lat_up", 30, {kExpertLatent, kHidden}, {kExpertLatent, kHidden}, err)) return false;
            if (!b.mxfp8(gp + "ffn_up_shexp.weight", mp + "shexp_up", kExpertHidden, kHidden)) { err = b.err; return false; }
            if (!b.mxfp8(gp + "ffn_down_shexp.weight", mp + "shexp_down", kHidden, kExpertHidden)) { err = b.err; return false; }
            if (!b.experts(gp + "ffn_up_exps.weight", gp + "ffn_down_exps.weight", moe_idx)) { err = b.err; return false; }
        }
    }
    if ((int)m.block_mixer_sublayer.size() != kNumBlocks || gdp != 32 || dsa != 8 || moe != 28 || dense != 4) {
        return fail("stock pattern did not produce 40 blocks / 32 GDP / 8 DSA / 28 MoE / 4 dense");
    }

    // Global text tensors.
    if (!b.raw_full("token_embd.weight", "token_embd", 30, {kHidden, kVocab}, {kHidden, kVocab}, err)) return false;
    if (!b.mxfp8("output.weight", "output", kVocab, kHidden)) { err = b.err; return false; }
    if (!b.raw_full("output_norm.weight", "output_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.prebake("hc_head_read.weight", "readout", VKind::PrebakeSigmoid, {3}, {3}, 12)) { err = b.err; return false; }

    // MTP plain block from the pack itself, exposed as the trailing NextN block blk.40.*.
    const std::string bp = "blk.40.";
    if (!b.raw_full(bp + "nextn.enorm.weight", "mtp.enorm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "nextn.hnorm.weight", "mtp.hnorm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "nextn.shared_head_norm.weight", "mtp.norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.mxfp8(bp + "nextn.eh_proj.weight", "mtp.eh_proj", kHidden, 2 * kHidden)) { err = b.err; return false; }
    if (!b.raw_full(bp + "attn_norm.weight", "mtp.attn_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "ffn_norm.weight", "mtp.ffn_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "ffn_pre_exp_norm.weight", "mtp.moe_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "ffn_gate_inp.weight", "mtp.moe_router", 30, {kHidden, 512}, {kHidden, 512}, err)) return false;
    if (!b.raw_full(bp + "exp_probs_b.bias", "mtp.moe_router_bias", 0, {512}, {512}, err)) return false;
    if (!b.raw_full(bp + "ffn_latent_down.weight", "mtp.moe_lat_down", 30, {kHidden, kExpertLatent}, {kHidden, kExpertLatent}, err)) return false;
    if (!b.raw_full(bp + "ffn_routed_norm.weight", "mtp.moe_lat_norm", 0, {kExpertLatent}, {kExpertLatent}, err)) return false;
    if (!b.raw_full(bp + "ffn_latent_up.weight", "mtp.moe_lat_up", 30, {kExpertLatent, kHidden}, {kExpertLatent, kHidden}, err)) return false;
    if (!b.mxfp8(bp + "ffn_up_shexp.weight", "mtp.shexp_up", kExpertHidden, kHidden)) { err = b.err; return false; }
    if (!b.mxfp8(bp + "ffn_down_shexp.weight", "mtp.shexp_down", kHidden, kExpertHidden)) { err = b.err; return false; }
    {
        const int64_t qd = (int64_t)kDsaHeads * kDsaHeadDim, kv = kDsaHeadDim, qkv_rows = qd + 2 * kv;
        if (!b.mxfp8(bp + "attn_q.weight", "mtp.attn_qkv", qkv_rows, kHidden, 0, qd)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "attn_k.weight", "mtp.attn_qkv", qkv_rows, kHidden, (uint64_t)qd, kv)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "attn_v.weight", "mtp.attn_qkv", qkv_rows, kHidden, (uint64_t)(qd + kv), kv)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "attn_output.weight", "mtp.attn_out", kHidden, qd)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "indexer.attn_q_b.weight", "mtp.idx_q", (int64_t)kIdxHeads * kIdxDim, kHidden)) { err = b.err; return false; }
        if (!b.bf16_slice(bp + "indexer.attn_k.weight", "mtp.idx_kw", kHidden, 144, 0, kIdxDim)) { err = b.err; return false; }
        if (!b.bf16_slice(bp + "indexer.proj.weight", "mtp.idx_kw", kHidden, 144, kIdxDim, kIdxHeads)) { err = b.err; return false; }
        if (!b.raw_full(bp + "indexer.q_norm.weight", "mtp.idx_q_norm", 0, {kHidden}, {kHidden}, err)) return false;
        if (!b.raw_full(bp + "indexer.q_norm.bias", "mtp.idx_q_norm_b", 0, {kHidden}, {kHidden}, err)) return false;
        if (!b.raw_full(bp + "indexer.k_norm.weight", "mtp.idx_k_norm", 0, {kIdxDim}, {kIdxDim}, err)) return false;
        if (!b.raw_full(bp + "indexer.k_norm.bias", "mtp.idx_k_norm_b", 0, {kIdxDim}, {kIdxDim}, err)) return false;
        if (!b.experts(bp + "ffn_up_exps.weight", bp + "ffn_down_exps.weight", 28)) { err = b.err; return false; }
    }

    // Every non-vision pack tensor must have been consumed exactly once by the explicit mapping.
    for (const auto& [name, t] : pack.tensors) {
        if (name.size() >= 2 && name[0] == 'v' && name[1] == '.') {
            m.skipped_vision.push_back(name);
            continue;
        }
        if (!b.used.count(name)) return fail("Basalt text tensor is not mapped (failing closed): " + name);
    }
    if (m.skipped_vision.size() != 186) {
        return fail("expected 30 vision blocks x 6 tensors + 6 global vision tensors = 186 skipped vision tensors, got " + std::to_string(m.skipped_vision.size()));
    }
    err.clear();
    return true;
}

// Build the MTP-only view from the base pack's own MTP block with the verified sidecar overlay
// applied to exactly the tensors it supplies; missing tensors stay resolved from the pack.
inline bool build_overlay_mapping(const Pack& pack, const Overlay& overlay, int overlay_shard,
                                  Mapping& m, std::string& err) {
    m = Mapping{};
    static const std::set<std::string> kPackMtp = {
        "mtp.enorm", "mtp.hnorm", "mtp.norm", "mtp.eh_proj", "mtp.attn_norm", "mtp.attn_qkv", "mtp.attn_out",
        "mtp.idx_q", "mtp.idx_kw", "mtp.idx_q_norm", "mtp.idx_q_norm_b", "mtp.idx_k_norm", "mtp.idx_k_norm_b",
        "mtp.ffn_norm", "mtp.moe_norm", "mtp.moe_router", "mtp.moe_router_bias", "mtp.moe_lat_down",
        "mtp.moe_lat_norm", "mtp.moe_lat_up", "mtp.shexp_up", "mtp.shexp_down"};
    for (const auto& [name, e] : overlay.entries) {
        if (name == "mtp.fuse") continue;
        if (!kPackMtp.count(name)) { err = overlay.path + ": sidecar supplies unknown/unsupported tensor '" + name + "'"; return false; }
        auto it = pack.tensors.find(name);
        if (it == pack.tensors.end()) { err = "base pack lacks sidecar-overlaid tensor " + name; return false; }
        if (e.bytes != it->second.bytes) { err = overlay.path + ": tensor " + name + " byte size differs from pack"; return false; }
    }
    detail::Builder b(m, pack, &overlay, overlay_shard);
    const std::string bp = "mtp_layers.0.";
    if (!b.raw_full(bp + "nextn.enorm.weight", "mtp.enorm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "nextn.hnorm.weight", "mtp.hnorm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "nextn.shared_head_norm.weight", "mtp.norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.mxfp8(bp + "nextn.eh_proj.weight", "mtp.eh_proj", kHidden, 2 * kHidden)) { err = b.err; return false; }
    if (!b.raw_full(bp + "attn_norm.weight", "mtp.attn_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "ffn_norm.weight", "mtp.ffn_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "ffn_pre_exp_norm.weight", "mtp.moe_norm", 0, {kHidden}, {kHidden}, err)) return false;
    if (!b.raw_full(bp + "ffn_gate_inp.weight", "mtp.moe_router", 30, {kHidden, 512}, {kHidden, 512}, err)) return false;
    if (!b.raw_full(bp + "exp_probs_b.bias", "mtp.moe_router_bias", 0, {512}, {512}, err)) return false;
    if (!b.raw_full(bp + "ffn_latent_down.weight", "mtp.moe_lat_down", 30, {kHidden, kExpertLatent}, {kHidden, kExpertLatent}, err)) return false;
    if (!b.raw_full(bp + "ffn_routed_norm.weight", "mtp.moe_lat_norm", 0, {kExpertLatent}, {kExpertLatent}, err)) return false;
    if (!b.raw_full(bp + "ffn_latent_up.weight", "mtp.moe_lat_up", 30, {kExpertLatent, kHidden}, {kExpertLatent, kHidden}, err)) return false;
    if (!b.mxfp8(bp + "ffn_up_shexp.weight", "mtp.shexp_up", kExpertHidden, kHidden)) { err = b.err; return false; }
    if (!b.mxfp8(bp + "ffn_down_shexp.weight", "mtp.shexp_down", kHidden, kExpertHidden)) { err = b.err; return false; }
    {
        const int64_t qd = (int64_t)kDsaHeads * kDsaHeadDim, kv = kDsaHeadDim, qkv_rows = qd + 2 * kv;
        if (!b.mxfp8(bp + "attn_q.weight", "mtp.attn_qkv", qkv_rows, kHidden, 0, qd)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "attn_k.weight", "mtp.attn_qkv", qkv_rows, kHidden, (uint64_t)qd, kv)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "attn_v.weight", "mtp.attn_qkv", qkv_rows, kHidden, (uint64_t)(qd + kv), kv)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "attn_output.weight", "mtp.attn_out", kHidden, qd)) { err = b.err; return false; }
        if (!b.mxfp8(bp + "indexer.attn_q_b.weight", "mtp.idx_q", (int64_t)kIdxHeads * kIdxDim, kHidden)) { err = b.err; return false; }
        if (!b.bf16_slice(bp + "indexer.attn_k.weight", "mtp.idx_kw", kHidden, 144, 0, kIdxDim)) { err = b.err; return false; }
        if (!b.bf16_slice(bp + "indexer.proj.weight", "mtp.idx_kw", kHidden, 144, kIdxDim, kIdxHeads)) { err = b.err; return false; }
        if (!b.raw_full(bp + "indexer.q_norm.weight", "mtp.idx_q_norm", 0, {kHidden}, {kHidden}, err)) return false;
        if (!b.raw_full(bp + "indexer.q_norm.bias", "mtp.idx_q_norm_b", 0, {kHidden}, {kHidden}, err)) return false;
        if (!b.raw_full(bp + "indexer.k_norm.weight", "mtp.idx_k_norm", 0, {kIdxDim}, {kIdxDim}, err)) return false;
        if (!b.raw_full(bp + "indexer.k_norm.bias", "mtp.idx_k_norm_b", 0, {kIdxDim}, {kIdxDim}, err)) return false;
        if (!b.experts(bp + "ffn_up_exps.weight", bp + "ffn_down_exps.weight", 28)) { err = b.err; return false; }
    }
    // Optional three-tap fuse matrix supplied only by the verified sidecar.
    auto fit = overlay.entries.find("mtp.fuse");
    if (fit != overlay.entries.end()) {
        const uint64_t want_bytes = (uint64_t)kHidden * (uint64_t)((3 * kHidden) / 128) * 132ull;
        if (fit->second.bytes != want_bytes) { err = overlay.path + ": mtp.fuse has unexpected byte size " + std::to_string(fit->second.bytes); return false; }
        VirtualTensor v;
        v.name = bp + "nextn.fuse.weight";
        v.source = "mtp.fuse";
        v.kind = VKind::Mxfp8;
        v.gguf_type = 1;
        v.dims = {3 * kHidden, kHidden};
        v.nbytes = want_bytes;
        v.shard = overlay_shard;
        v.abs_offset = fit->second.abs_offset;
        m.tensors.push_back(std::move(v));
        b.used_overlay.insert("mtp.fuse");
    }
    for (const auto& [name, e] : overlay.entries) {
        if (!b.used_overlay.count(name)) { err = overlay.path + ": sidecar tensor '" + name + "' was not consumed"; return false; }
    }
    err.clear();
    return true;
}

// MXFP8 exact CPU decoding helpers (independent of the GPU kernels; tested against Krater's decoder).
// E4M3FN: exponent bias 7, codes 0x7F/0xFF are NaN; subnormal m*2^-9.
inline float e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 15u && m == 7u) {
        uint32_t nan_bits = sign | 0x7FC00000u;
        float v; std::memcpy(&v, &nan_bits, 4); return v;
    }
    float v = (e == 0u) ? ((float)m * (1.0f / 512.0f)) : std::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
    return sign ? -v : v;
}

// UE8M0 as Krater's MXFP8 kernels decode it: 2^(u-127), 0 -> 2^-127, 0xFF -> 0.
inline float ue8m0_to_f32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    return std::ldexp(1.0f, (int)u - 127);
}

inline float decode_mxfp8_value(const uint8_t* block, int i) {
    const uint8_t code = block[4 + i];
    return e4m3fn_to_f32(code) * ue8m0_to_f32(block[i >> 5]);
}

inline void decode_mxfp8_to_f32(const uint8_t* src, float* dst, size_t nblocks) {
    for (size_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = src + b * 132;
        for (int i = 0; i < 128; ++i) dst[b * 128 + (size_t)i] = decode_mxfp8_value(blk, i);
    }
}

// Lossless byte shuffle: Basalt block [4 scales | 128 codes] -> Strata FP8_B32 four blocks [32 codes | 1 scale].
// Same total bytes (132); no arithmetic or rounding.
inline void convert_mxfp8_to_fp8b32(const uint8_t* src, uint8_t* dst, size_t nblocks) {
    for (size_t b = 0; b < nblocks; ++b) {
        const uint8_t* s = src + b * 132;
        uint8_t* d = dst + b * 132;
        for (int q = 0; q < 4; ++q) {
            std::memcpy(d + q * 33, s + 4 + q * 32, 32);
            d[q * 33 + 32] = s[q];
        }
    }
}

inline std::string mapping_summary(const Mapping& m) {
    std::string s;
    s.reserve(256);
    s += "virtual_tensors=" + std::to_string(m.tensors.size()) +
         " blocks=" + std::to_string(m.block_mixer_sublayer.size()) +
         " skipped_vision=" + std::to_string(m.skipped_vision.size());
    return s;
}

} // namespace strata::nemochonk::basalt
