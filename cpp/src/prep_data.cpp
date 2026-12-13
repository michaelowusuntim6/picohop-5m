// CLI: raw UTF-8 text <-> vocab.trie <-> 64-byte-aligned .shard files.
#include "tokenizer.hpp"

#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    f.seekg(0);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) f.read(out.data(), sz);
    return static_cast<bool>(f);
}

std::string fold_word(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return s;
}

void usage() {
    std::cerr << "Usage:\n"
              << "  prep_data build-trie <wordlist.txt> <vocab.trie>\n"
              << "  prep_data tokenize <input.txt> <vocab.trie> <out.shard>\n"
              << "  prep_data <input.txt> <vocab.trie> <out.shard>\n";
}

}  // namespace

int main(int argc, char** argv) {
    using namespace picohop;

    if (argc >= 2 && std::string(argv[1]) == "build-trie") {
        if (argc != 4) { usage(); return 1; }
        std::string text;
        if (!read_file(argv[2], text)) {
            std::cerr << "prep_data: cannot read wordlist " << argv[2] << "\n";
            return 1;
        }
        std::vector<std::pair<std::string, uint16_t>> words;
        size_t pos = 0;
        uint16_t next_id = 262;
        while (pos <= text.size() && next_id < 4096) {
            const size_t eol = text.find('\n', pos);
            const size_t end = (eol == std::string::npos) ? text.size() : eol;
            std::string w = fold_word(text.substr(pos, end - pos));
            while (!w.empty() && (w.back() == '\r' || w.back() == ' ')) w.pop_back();
            while (!w.empty() && (w.front() == ' ' || w.front() == '\t')) w.erase(w.begin());
            if (!w.empty()) {
                words.emplace_back(w, next_id++);
            }
            if (eol == std::string::npos) break;
            pos = eol + 1;
        }
        if (!build_vocab_trie(words, 4096, argv[3])) {
            std::cerr << "prep_data: failed to write trie " << argv[3] << "\n";
            return 1;
        }
        std::cout << "vocab.trie: " << words.size() << " subwords -> " << argv[3] << "\n";
        return 0;
    }

    std::string input, trie_path, shard_path;
    if (argc == 5 && std::string(argv[1]) == "tokenize") {
        input = argv[2]; trie_path = argv[3]; shard_path = argv[4];
    } else if (argc == 4) {
        input = argv[1]; trie_path = argv[2]; shard_path = argv[3];
    } else {
        usage();
        return 1;
    }

    TrieVocab vocab;
    if (!vocab.load(trie_path)) {
        std::cerr << "prep_data: cannot load trie " << trie_path << "\n";
        return 1;
    }
    std::string text;
    if (!read_file(input, text)) {
        std::cerr << "prep_data: cannot read input " << input << "\n";
        return 1;
    }

    std::vector<uint16_t> tokens;
    vocab.encode(text, tokens);
    tokens.push_back(2);  // <|endoftext|> terminates the document

    if (!write_shard(shard_path, tokens.data(), tokens.size())) {
        std::cerr << "prep_data: cannot write shard " << shard_path << "\n";
        return 1;
    }
    std::cout << "shard: " << tokens.size() << " tokens (" << text.size()
              << " input bytes) -> " << shard_path << "\n";
    return 0;
}
