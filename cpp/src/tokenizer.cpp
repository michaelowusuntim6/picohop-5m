#include "tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace picohop {
namespace {

constexpr uint32_t kHeaderBytes = 64;
constexpr uint32_t kAlign = 64;

inline uint8_t fold(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32) : c;
}

void put_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xff));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xff));
}

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xff));
}

void put_u64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xff));
}

uint16_t get_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t get_u32(const uint8_t* p) {
    uint32_t x = 0;
    for (int i = 0; i < 4; ++i) x |= static_cast<uint32_t>(p[i]) << (8 * i);
    return x;
}

uint32_t align_up(uint32_t x, uint32_t a) { return (x + a - 1) / a * a; }

struct BuildNode {
    int32_t token_id = -1;
    uint16_t first_child = 0;
    uint16_t next_sibling = 0;
    uint8_t byte_val = 0;
};

}  // namespace

bool build_vocab_trie(const std::vector<std::pair<std::string, uint16_t>>& words,
                      uint16_t vocab_size, const std::string& path) {
    if (vocab_size < 262) return false;

    // Node 0 = sentinel, node 1 = root.
    std::vector<BuildNode> nodes(2);
    for (const auto& w : words) {
        if (w.second >= vocab_size || w.second < 262) return false;
        uint32_t cur = 1;
        for (size_t i = 0; i < w.first.size(); ++i) {
            const uint8_t b = fold(static_cast<uint8_t>(w.first[i]));
            uint32_t child = nodes[cur].first_child;
            uint32_t found = 0;
            while (child != 0) {
                if (nodes[child].byte_val == b) { found = child; break; }
                child = nodes[child].next_sibling;
            }
            if (found == 0) {
                if (nodes.size() >= 65535) return false;
                found = static_cast<uint32_t>(nodes.size());
                BuildNode n;
                n.byte_val = b;
                n.next_sibling = nodes[cur].first_child;
                nodes[cur].first_child = static_cast<uint16_t>(found);
                nodes.push_back(n);
            }
            cur = found;
        }
        nodes[cur].token_id = static_cast<int32_t>(w.second);
    }

    // Decode strings for all ids, then build offsets[4097] + blob.
    std::vector<std::string> strings(vocab_size);
    for (uint32_t i = 0; i < 6; ++i) strings[i] = kSpecialTokens[i];
    for (uint32_t i = 6; i < 262; ++i) strings[i] = std::string(1, static_cast<char>(i - 6));
    for (const auto& w : words) strings[w.second] = w.first;

    std::vector<uint16_t> offsets(static_cast<size_t>(vocab_size) + 1, 0);
    std::vector<uint8_t> blob;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        offsets[i] = static_cast<uint16_t>(blob.size());
        blob.insert(blob.end(), strings[i].begin(), strings[i].end());
        if (blob.size() > 0xffff) return false;
    }
    offsets[vocab_size] = static_cast<uint16_t>(blob.size());

    const uint32_t node_bytes = static_cast<uint32_t>(nodes.size()) * 16;
    const uint32_t decode_offset = align_up(kHeaderBytes + node_bytes, kAlign);

    std::vector<uint8_t> out;
    out.reserve(decode_offset + offsets.size() * 2 + blob.size() + kAlign);
    // -- 64-byte header ---------------------------------------------------
    out.insert(out.end(), {'T', 'R', 'I', 'E'});
    put_u32(out, 1);            // version
    put_u32(out, vocab_size);
    put_u32(out, static_cast<uint32_t>(nodes.size()));
    put_u32(out, 1);            // case_fold
    out.resize(kHeaderBytes, 0);
    // -- flat node array --------------------------------------------------
    for (const auto& n : nodes) {
        put_u32(out, static_cast<uint32_t>(n.token_id));
        put_u16(out, n.first_child);
        put_u16(out, n.next_sibling);
        out.push_back(n.byte_val);
        out.resize(out.size() + 7, 0);
    }
    out.resize(decode_offset, 0);
    // -- decode table -----------------------------------------------------
    for (uint16_t o : offsets) put_u16(out, o);
    out.insert(out.end(), blob.begin(), blob.end());
    out.resize(align_up(static_cast<uint32_t>(out.size()), kAlign), 0);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool TrieVocab::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < static_cast<std::streamsize>(kHeaderBytes)) return false;
    f.seekg(0);
    data_.resize(static_cast<size_t>(sz));
    f.read(reinterpret_cast<char*>(data_.data()), sz);
    if (!f) return false;

    if (std::memcmp(data_.data(), "TRIE", 4) != 0) return false;
    if (get_u32(data_.data() + 4) != 1) return false;  // version

    vocab_size_ = get_u32(data_.data() + 8);
    num_nodes_ = get_u32(data_.data() + 12);
    decode_offset_ = align_up(kHeaderBytes + num_nodes_ * 16, kAlign);
    if (vocab_size_ == 0 || num_nodes_ == 0) return false;
    if (data_.size() < decode_offset_ + static_cast<size_t>(vocab_size_ + 1) * 2) return false;
    return true;
}

TrieNode TrieVocab::node(uint32_t idx) const {
    TrieNode n{};
    if (idx == 0 || idx >= num_nodes_) return n;
    std::memcpy(&n, data_.data() + kHeaderBytes + static_cast<size_t>(idx) * 16, 16);
    return n;
}

uint32_t TrieVocab::find_child(uint32_t parent, uint8_t byte) const {
    uint16_t c = node(parent).first_child;
    while (c != 0) {
        const TrieNode n = node(c);
        if (n.byte_val == byte) return c;
        c = n.next_sibling;
    }
    return 0;
}

void TrieVocab::encode(const std::string& text, std::vector<uint16_t>& out) const {
    out.clear();
    size_t i = 0;
    while (i < text.size()) {
        // Special tokens are matched verbatim before any case folding.
        if (text[i] == '<') {
            bool matched = false;
            for (uint32_t s = 0; s < 6; ++s) {
                const std::string sp(kSpecialTokens[s]);
                if (i + sp.size() <= text.size() && text.compare(i, sp.size(), sp) == 0) {
                    out.push_back(static_cast<uint16_t>(s));
                    i += sp.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }

        const uint8_t raw = static_cast<uint8_t>(text[i]);
        const uint8_t c = fold(raw);
        uint32_t cur = find_child(1, c);  // root is node 1
        int best_id = -1;
        size_t best_len = 0;
        size_t j = i;
        while (cur != 0) {
            ++j;
            const TrieNode n = node(cur);
            if (n.token_id >= 0) {
                best_id = n.token_id;
                best_len = j - i;
            }
            if (j >= text.size()) break;
            cur = find_child(cur, fold(static_cast<uint8_t>(text[j])));
        }
        if (best_id >= 0) {
            out.push_back(static_cast<uint16_t>(best_id));
            i += best_len;
        } else {
            out.push_back(static_cast<uint16_t>(6 + raw));
            ++i;
        }
    }
}

void TrieVocab::decode(const uint16_t* tokens, size_t n, std::string& out) const {
    out.clear();
    const size_t blob_start = decode_offset_ + static_cast<size_t>(vocab_size_ + 1) * 2;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t t = tokens[i];
        if (t < 6) {
            out += kSpecialTokens[t];
        } else if (t < 262) {
            out += static_cast<char>(t - 6);
        } else if (t < vocab_size_) {
            const uint16_t a = get_u16(data_.data() + decode_offset_ + t * 2);
            const uint16_t b = get_u16(data_.data() + decode_offset_ + (t + 1) * 2);
            if (b >= a && blob_start + b <= data_.size()) {
                out.append(reinterpret_cast<const char*>(data_.data() + blob_start + a), b - a);
            }
        }
    }
}

bool write_shard(const std::string& path, const uint16_t* tokens, size_t n,
                 uint32_t vocab_size, uint16_t eos_token) {
    std::vector<uint8_t> out;
    out.reserve(64 + n * 2);
    out.insert(out.end(), {'S', 'H', 'R', 'D'});  // 0x44524853 little-endian
    put_u32(out, 1);
    put_u32(out, vocab_size);
    put_u32(out, eos_token);
    put_u64(out, static_cast<uint64_t>(n));
    uint64_t docs = 0;
    for (size_t i = 0; i < n; ++i) if (tokens[i] == eos_token) ++docs;
    put_u64(out, docs);
    out.resize(64, 0);
    for (size_t i = 0; i < n; ++i) put_u16(out, tokens[i]);
    out.resize(align_up(static_cast<uint32_t>(out.size()), kAlign), 0);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

}  // namespace picohop
