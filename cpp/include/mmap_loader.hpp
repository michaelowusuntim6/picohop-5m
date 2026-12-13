#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace picohop {

// Zero-copy disk -> address-space shard reader with a fixed 64 MB staging
// window. When the window is refilled, unconsumed bytes are shifted to the
// front with memmove (boundary-aligned carry) before the next mmap segment is
// copied in. Assembling a mini-batch performs one final copy into uint16_t.
class MMapShardLoader {
public:
    explicit MMapShardLoader(const std::string& path, size_t window_bytes = 64u << 20);
    ~MMapShardLoader();

    MMapShardLoader(const MMapShardLoader&) = delete;
    MMapShardLoader& operator=(const MMapShardLoader&) = delete;

    bool good() const { return good_; }
    uint32_t vocab_size() const { return vocab_size_; }
    uint16_t eos_token() const { return eos_token_; }
    uint64_t num_tokens() const { return num_tokens_; }
    uint64_t num_docs() const { return num_docs_; }
    uint64_t cursor() const { return token_cursor_; }

    // Copy up to n tokens into out; returns how many were copied. 0 at EOF.
    size_t read(uint16_t* out, size_t n);

    void reset();

private:
    void map_next();
    void refill();

    int fd_ = -1;
    std::string path_;
    uint64_t file_size_ = 0;
    uint32_t vocab_size_ = 0;
    uint16_t eos_token_ = 2;
    uint64_t num_tokens_ = 0;
    uint64_t num_docs_ = 0;

    size_t window_bytes_ = 0;
    size_t page_size_ = 4096;

    uint8_t* buf_ = nullptr;      // 64-byte-aligned staging buffer
    size_t buf_pos_ = 0;
    size_t buf_valid_ = 0;

    uint8_t* map_ = nullptr;      // current mmap segment
    size_t map_len_ = 0;
    size_t map_cursor_ = 0;
    uint64_t fill_token_ = 0;     // next global token index to stage

    uint64_t token_cursor_ = 0;   // next global token index delivered
    bool good_ = false;
};

}  // namespace picohop
