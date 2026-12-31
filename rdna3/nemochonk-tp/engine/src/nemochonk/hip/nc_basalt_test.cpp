// CPU regression tests for the read-only Basalt v2 adapter and its exact MXFP8 decode.
#include "nc_gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

using namespace strata::nemochonk;
using namespace strata::nemochonk::basalt;

static void test_json() {
    Json j;
    std::string err;
    const std::string text = "{\"a\":1,\"b\":[true,false,\"x\\u00e9\\n\"],\"c\":-2.5e3,\"d\":{\"k\":\"v\"}}";
    assert(detail::parse_json(text.data(), text.size(), j, err));
    assert(j.get("a")->i64() == 1);
    assert(j.get("b")->arr.size() == 3);
    assert(j.get("b")->arr[2].str == std::string("x\xc3\xa9\n"));
    assert(j.get("c")->num == -2500.0);
    assert(j.get("d")->get("k")->str == "v");
    // malformed / duplicate keys / trailing bytes must fail
    const char* bad[] = {"{\"a\":1,\"a\":2}", "{\"a\":}", "[1,2", "{\"a\":1} x", "\"\\ud800\""};
    for (const char* s : bad) {
        Json k;
        err.clear();
        assert(!detail::parse_json(s, std::strlen(s), k, err));
        assert(!err.empty());
    }
}

static void test_mxfp8_decode() {
    // Exact E4M3FN table checks.
    assert(e4m3fn_to_f32(0x00) == 0.0f);
    assert(e4m3fn_to_f32(0x80) == 0.0f);
    assert(e4m3fn_to_f32(0x01) == std::ldexp(1.0f, -9));
    assert(e4m3fn_to_f32(0x08) == std::ldexp(1.0f, -6));
    assert(e4m3fn_to_f32(0x38) == 1.0f);
    assert(e4m3fn_to_f32(0xB8) == -1.0f);
    assert(e4m3fn_to_f32(0x7E) == 448.0f);
    assert(e4m3fn_to_f32(0xFE) == -448.0f);
    assert(std::isnan(e4m3fn_to_f32(0x7F)));
    assert(std::isnan(e4m3fn_to_f32(0xFF)));
    // UE8M0 special values as Krater's MXFP8 kernels define them.
    assert(ue8m0_to_f32(0) == std::ldexp(1.0f, -127));
    assert(ue8m0_to_f32(127) == 1.0f);
    assert(ue8m0_to_f32(128) == 2.0f);
    assert(ue8m0_to_f32(0xFE) == std::ldexp(1.0f, 127));
    assert(ue8m0_to_f32(0xFF) == 0.0f);

    // Two Basalt MXFP8 blocks: four UE8M0 scales then 128 E4M3 codes.  Build expected values
    // independently and compare both the direct decoder and the FP8_B32 byte-shuffle path.
    std::vector<uint8_t> raw(2 * 132, 0);
    for (int b = 0; b < 2; ++b) {
        uint8_t* blk = raw.data() + b * 132;
        blk[0] = 127; blk[1] = 128; blk[2] = 126; blk[3] = 0;
        for (int i = 0; i < 128; ++i) {
            // include +0, -0, subnormal, 1, -1, 448, -448 and NaN code
            static const uint8_t codes[] = {0x00, 0x80, 0x01, 0x08, 0x38, 0xB8, 0x7E, 0xFE, 0x7F, 0x7C, 0x3C};
            blk[4 + i] = codes[(i + b * 3) % (sizeof(codes) / sizeof(codes[0]))];
        }
    }
    std::vector<float> direct(256);
    decode_mxfp8_to_f32(raw.data(), direct.data(), 2);
    for (size_t i = 0; i < direct.size(); ++i) {
        const uint8_t* blk = raw.data() + (i / 128) * 132;
        const float sc = std::ldexp(1.0f, (int)blk[(i % 128) / 32] - 127);
        const uint8_t c = blk[4 + (i % 128)];
        const int e = (c >> 3) & 15, m = c & 7;
        float v;
        if (e == 15 && m == 7) v = std::nanf("");
        else v = (e == 0 ? (float)m / 512.0f : std::ldexp(1.0f + m * 0.125f, e - 7)) * (c & 0x80 ? -1.0f : 1.0f);
        v *= sc;
        if (std::isnan(v)) assert(std::isnan(direct[i]));
        else assert(direct[i] == v);
    }
    // byte shuffle preserves bytes and the existing FP8_B32 dequant path returns the same floats
    std::vector<uint8_t> shuffled(2 * 132, 0);
    convert_mxfp8_to_fp8b32(raw.data(), shuffled.data(), 2);
    for (size_t b = 0; b < 2; ++b) {
        for (int q = 0; q < 4; ++q) {
            assert(std::memcmp(shuffled.data() + b * 132 + q * 33, raw.data() + b * 132 + 4 + q * 32, 32) == 0);
            assert(shuffled[b * 132 + q * 33 + 32] == raw[b * 132 + q]);
        }
    }
    std::vector<float> via(256);
    for (int64_t r = 0; r < 2; ++r) {
        assert(nc_dq::dequant_row_f32(NcQuantType::FP8_B32, shuffled.data() + (size_t)r * 33 * 4,
                                      via.data() + (size_t)r * 128, 128));
    }
    for (size_t i = 0; i < 256; ++i) {
        if (std::isnan(direct[i])) assert(std::isnan(via[i]));
        else assert(via[i] == direct[i]);
    }
}

static void test_header_fail_closed() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "nc_basalt_test_tmp";
    std::error_code ec;
    fs::create_directories(dir, ec);
    auto write = [&](const std::string& name, const std::vector<uint8_t>& b) {
        std::ofstream f((dir / name).string(), std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    };
    std::vector<uint8_t> h(128, 0);
    Pack p;
    std::string err;
    // wrong magic
    std::memcpy(h.data(), "NOTBASLT", 8);
    write("badmagic.basalt", h);
    assert(!open_pack((dir / "badmagic.basalt").string(), p, err));
    // valid magic, unsupported version
    std::memset(h.data(), 0, h.size());
    std::memcpy(h.data(), "BASALTMF", 8);
    uint32_t ver = 1; std::memcpy(h.data() + 8, &ver, 4);
    write("badver.basalt", h);
    assert(!open_pack((dir / "badver.basalt").string(), p, err));
    // version 2 but table file_bytes mismatch
    ver = 2; std::memcpy(h.data() + 8, &ver, 4);
    uint32_t ns = 1; std::memcpy(h.data() + 12, &ns, 4);
    write("badlen.basalt", h);
    assert(!open_pack((dir / "badlen.basalt").string(), p, err));
    // malformed sidecar header (not JSON / overlap)
    {
        std::vector<uint8_t> s(16, 0);
        uint64_t n = 4; std::memcpy(s.data(), &n, 8);
        std::memcpy(s.data() + 8, "nope", 4);
        write("bad.mtp", s);
        Overlay ov;
        assert(!parse_overlay((dir / "bad.mtp").string(), ov, err));
        const std::string js = "{\"mtp.a\":[0,10],\"mtp.b\":[5,10]}";
        std::vector<uint8_t> t(8 + js.size() + 32, 0);
        n = js.size(); std::memcpy(t.data(), &n, 8);
        std::memcpy(t.data() + 8, js.data(), js.size());
        write("overlap.mtp", t);
        assert(!parse_overlay((dir / "overlap.mtp").string(), ov, err));
    }
    fs::remove_all(dir, ec);
}

int main() {
    test_json();
    test_mxfp8_decode();
    test_header_fail_closed();
    std::printf("nc_basalt_test: OK\n");
    return 0;
}
