// CPU-only prompt renderer for benchmark request IDs.
// Mirrors the CLI tokenization paths in nc_main.cpp without loading weights or a GPU.
#include "nc_tekken.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL MODE REASONING INPUT_FILE\n"
                             "MODE: chat | turns | prompt\n", argv[0]);
        return 2;
    }
    std::string model = argv[1], mode = argv[2], reasoning = argv[3], input = argv[4];
    strata::nemochonk::TekkenTokenizer tok;
    std::string err;
    if (!tok.load_auto(model, err)) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }
    std::ifstream in(input, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", input.c_str()); return 1; }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // CLI prompt helper strips trailing LF bytes only (preserves a trailing CR).
    while (!raw.empty() && raw.back() == '\n') raw.pop_back();
    std::vector<int> ids;
    if (mode == "chat") {
        ids = tok.encode_chat_v15(raw, "", reasoning);
    } else if (mode == "prompt") {
        ids.push_back(strata::nemochonk::TekkenTokenizer::ID_BOS);
        auto enc = tok.encode_plain(raw);
        ids.insert(ids.end(), enc.begin(), enc.end());
    } else if (mode == "turns") {
        std::vector<strata::nemochonk::TekkenTokenizer::ChatMessage> msgs;
        size_t p = 0;
        while (p <= raw.size()) {
            size_t e = raw.find('\n', p);
            if (e == std::string::npos) e = raw.size();
            std::string line = raw.substr(p, e - p);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) {
                size_t tab = line.find('\t');
                if (tab == std::string::npos) { std::fprintf(stderr, "bad turn line\n"); return 1; }
                strata::nemochonk::TekkenTokenizer::ChatMessage m;
                m.role = line.substr(0, tab);
                m.content = line.substr(tab + 1);
                for (size_t at = m.content.find("\\n"); at != std::string::npos; at = m.content.find("\\n", at + 1))
                    m.content.replace(at, 2, "\n");
                msgs.push_back(std::move(m));
            }
            if (e == raw.size()) break;
            p = e + 1;
        }
        ids = tok.encode_chat_v15_messages(msgs, reasoning);
    } else {
        std::fprintf(stderr, "bad mode %s\n", mode.c_str());
        return 2;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::fputc(' ', stdout);
        std::printf("%d", ids[i]);
    }
    std::fputc('\n', stdout);
    return 0;
}
