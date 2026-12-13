#include "mmap_loader.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

bool same(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    return a == b;
}

}  // namespace

int main() {
    using namespace picohop;

    const std::string trie_path = "/tmp/opencode/picohop_test_vocab.trie";
    const std::string shard_path = "/tmp/opencode/picohop_test.shard";
    std::remove(trie_path.c_str());
    std::remove(shard_path.c_str());

    // Subword ids begin at 262 (ids 0..5 specials, 6..261 byte fallback).
    const std::vector<std::pair<std::string, uint16_t>> words = {
        {"hello", 262}, {"world", 263}, {"the", 264}, {"cat", 265},
        {"quick", 266}, {"brown", 267}, {"fox", 268}, {"jumps", 269},
        {"a", 270}, {"i", 271}, {"is", 272}, {"test", 273},
        {"pico", 274}, {"hop", 275}, {"paris", 276}, {"france", 277},
        {"recall", 278}, {"model", 279}, {"neural", 280}, {"data", 281},
    };

    check(build_vocab_trie(words, 4096, trie_path), "build trie file");
    TrieVocab vocab;
    check(vocab.load(trie_path), "load trie file");
    check(vocab.vocab_size() == 4096, "vocab size 4096");
    check(vocab.num_nodes() > 1, "non-empty node array");

    std::vector<uint16_t> ids;
    std::string text;

    // 1. ASCII longest-match.
    vocab.encode("hello world", ids);
    check(same(ids, {262, static_cast<uint16_t>(6 + ' '), 263}),
          "ASCII words encode to subword ids");
    vocab.decode(ids.data(), ids.size(), text);
    check(text == "hello world", "ASCII decode round-trip");

    // 2. Case-folding of proper nouns / uppercase text.
    vocab.encode("Hello WORLD", ids);
    check(same(ids, {262, static_cast<uint16_t>(6 + ' '), 263}),
          "uppercase folds to same subword ids");
    vocab.decode(ids.data(), ids.size(), text);
    check(text == "hello world", "case-folded decode is lowercase");

    // 3. Longest match: 'cat' is a word, 'cats' is not -> cat + byte 's'.
    vocab.encode("cats", ids);
    check(same(ids, {265, static_cast<uint16_t>(6 + 's')}), "longest-match then byte fallback");
    vocab.decode(ids.data(), ids.size(), text);
    check(text == "cats", "mixed word/byte decode round-trip");

    // 4. Multi-byte UTF-8 falls back to raw byte tokens 6..261.
    const std::string utf8 = "na\xC3\xAFve";
    vocab.encode(utf8, ids);
    bool has_fallback = false;
    for (uint16_t t : ids) {
        if (t == static_cast<uint16_t>(6 + 0xC3) || t == static_cast<uint16_t>(6 + 0xAF)) {
            has_fallback = true;
        }
    }
    check(has_fallback, "UTF-8 bytes use fallback token range");
    vocab.decode(ids.data(), ids.size(), text);
    check(text == utf8, "UTF-8 byte-fallback round-trip is lossless");

    // 5. All six special tokens, in one stream.
    vocab.encode("<|pad|><|unk|><|endoftext|><|system|><|user|><|assistant|>", ids);
    check(same(ids, {0, 1, 2, 3, 4, 5}), "all six special tokens encode");
    vocab.decode(ids.data(), ids.size(), text);
    check(text == "<|pad|><|unk|><|endoftext|><|system|><|user|><|assistant|>",
          "special token decode round-trip");

    // 6. Mixed specials + case folding + punctuation.
    vocab.encode("<|user|>Hello, cat!<|endoftext|>", ids);
    vocab.decode(ids.data(), ids.size(), text);
    check(text == "<|user|>hello, cat!<|endoftext|>", "mixed stream round-trip");

    // 7. Shard writer + mmap loader, read in odd-sized chunks to exercise the
    //    memmove boundary carry.
    std::vector<uint16_t> expected;
    for (int r = 0; r < 40; ++r) {
        vocab.encode("the quick brown fox jumps over the lazy data model<|endoftext|>", ids);
        expected.insert(expected.end(), ids.begin(), ids.end());
    }
    check(write_shard(shard_path, expected.data(), expected.size()), "write shard file");

    MMapShardLoader loader(shard_path, 64u << 20);
    check(loader.good(), "mmap shard opens");
    check(loader.vocab_size() == 4096, "shard header vocab size");
    check(loader.eos_token() == 2, "shard header eos token");
    check(loader.num_tokens() == expected.size(), "shard header token count");

    std::vector<uint16_t> got;
    uint16_t chunk[7];
    size_t total = 0;
    while (true) {
        const size_t k = loader.read(chunk, 7);
        if (k == 0) break;
        got.insert(got.end(), chunk, chunk + k);
        total += k;
        if (total > expected.size() + 100) break;  // safety
    }
    check(total == expected.size(), "mmap loader yields all tokens");
    check(got == expected, "mmap loader round-trip exact");

    loader.reset();
    check(loader.cursor() == 0 && loader.read(chunk, 1) == 1 && chunk[0] == expected[0],
          "mmap loader reset");

    std::printf("\n%s (%d failure(s))\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED",
                failures);
    std::remove(trie_path.c_str());
    std::remove(shard_path.c_str());
    return failures == 0 ? 0 : 1;
}
