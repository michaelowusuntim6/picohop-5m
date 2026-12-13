#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace picohop {

// Fixed 16-byte node (BINARY_FORMAT.md section 4B). Node 0 is the "none"
// sentinel; the trie root is node 1.
struct TrieNode {
    int32_t  token_id;      // >= 0: valid word end, -1: no word ends here
    uint16_t first_child;   // 0 == none
    uint16_t next_sibling;  // 0 == none
    uint8_t  byte_val;
    uint8_t  pad[7];
};

static_assert(sizeof(TrieNode) == 16, "TrieNode must be exactly 16 bytes");

// Special token strings, indexed by token id 0..5.
const char* const kSpecialTokens[6] = {
    "<|pad|>", "<|unk|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>"
};

// Write a vocab.trie from (word, token_id) pairs. Subword ids are expected to
// start at 262; ids 0..5 and 6..261 are filled in automatically by the builder.
bool build_vocab_trie(const std::vector<std::pair<std::string, uint16_t>>& words,
                      uint16_t vocab_size, const std::string& path);

class TrieVocab {
public:
    bool load(const std::string& path);

    // Longest-match walk with ASCII case folding; unmatched bytes fall back to
    // token id 6 + raw_byte_value.
    void encode(const std::string& text, std::vector<uint16_t>& out) const;

    // Inverse of encode (case-folded words decode to their canonical form).
    void decode(const uint16_t* tokens, size_t n, std::string& out) const;

    uint32_t vocab_size() const { return vocab_size_; }
    uint32_t num_nodes()  const { return num_nodes_;  }

private:
    TrieNode node(uint32_t idx) const;
    uint32_t find_child(uint32_t parent, uint8_t byte) const;

    std::vector<uint8_t> data_;
    uint32_t vocab_size_ = 0;
    uint32_t num_nodes_ = 0;
    uint32_t decode_offset_ = 0;  // byte offset of uint16 offsets[4097]
};

// Write a 64-byte-aligned .shard file from token ids.
bool write_shard(const std::string& path, const uint16_t* tokens, size_t n,
                 uint32_t vocab_size = 4096, uint16_t eos_token = 2);

}  // namespace picohop
