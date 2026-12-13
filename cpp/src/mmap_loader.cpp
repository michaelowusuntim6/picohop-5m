#include "mmap_loader.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace picohop {
namespace {

uint32_t get_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t get_u64_le(const uint8_t* p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= static_cast<uint64_t>(p[i]) << (8 * i);
    return x;
}

}  // namespace

MMapShardLoader::MMapShardLoader(const std::string& path, size_t window_bytes)
    : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return;

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 64) {
        ::close(fd_);
        fd_ = -1;
        return;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);

    uint8_t hdr[64];
    const ssize_t got = ::pread(fd_, hdr, 64, 0);
    if (got != 64 || std::memcmp(hdr, "SHRD", 4) != 0 || get_u32_le(hdr + 4) != 1) {
        ::close(fd_);
        fd_ = -1;
        return;
    }
    vocab_size_ = get_u32_le(hdr + 8);
    eos_token_ = static_cast<uint16_t>(get_u32_le(hdr + 12));
    num_tokens_ = get_u64_le(hdr + 16);
    num_docs_ = get_u64_le(hdr + 24);
    if (num_tokens_ > (file_size_ - 64) / 2) {
        ::close(fd_);
        fd_ = -1;
        return;
    }

    page_size_ = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    if (page_size_ == 0) page_size_ = 4096;

    window_bytes_ = std::max<size_t>(page_size_ * 2, window_bytes);
    window_bytes_ = std::min<uint64_t>(window_bytes_, std::max<uint64_t>(64, file_size_));
    window_bytes_ -= window_bytes_ % 2;  // never split a uint16_t token

    void* p = nullptr;
    if (::posix_memalign(&p, 64, window_bytes_) != 0) {
        ::close(fd_);
        fd_ = -1;
        return;
    }
    buf_ = static_cast<uint8_t*>(p);

    fill_token_ = 0;
    map_next();
    good_ = true;
}

MMapShardLoader::~MMapShardLoader() {
    if (map_) ::munmap(map_, map_len_);
    if (buf_) std::free(buf_);
    if (fd_ >= 0) ::close(fd_);
}

void MMapShardLoader::map_next() {
    if (map_) {
        ::munmap(map_, map_len_);
        map_ = nullptr;
        map_len_ = 0;
        map_cursor_ = 0;
    }
    if (fill_token_ >= num_tokens_) return;

    const uint64_t raw = 64 + fill_token_ * 2;          // even by construction
    const uint64_t aligned = raw & ~static_cast<uint64_t>(page_size_ - 1);
    const uint64_t remaining = file_size_ - aligned;
    const size_t len = static_cast<size_t>(std::min<uint64_t>(window_bytes_, remaining));
    void* m = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd_, static_cast<off_t>(aligned));
    if (m == MAP_FAILED) return;
    map_ = static_cast<uint8_t*>(m);
    map_len_ = len;
    map_cursor_ = static_cast<size_t>(raw - aligned);   // skip header/padding
}

void MMapShardLoader::refill() {
    // Move any unconsumed bytes to the front of the staging buffer.
    size_t carry = buf_valid_ - buf_pos_;
    if (carry != 0) std::memmove(buf_, buf_ + buf_pos_, carry);
    buf_pos_ = 0;
    buf_valid_ = carry;

    while (buf_valid_ + 2 <= window_bytes_ && fill_token_ < num_tokens_) {
        if (map_ == nullptr || map_cursor_ >= map_len_) {
            map_next();
            if (map_ == nullptr) break;
        }
        size_t want = std::min(window_bytes_ - buf_valid_, map_len_ - map_cursor_);
        want -= want % 2;  // keep token alignment
        if (want == 0) break;
        std::memcpy(buf_ + buf_valid_, map_ + map_cursor_, want);
        buf_valid_ += want;
        map_cursor_ += want;
        fill_token_ += want / 2;
    }
}

size_t MMapShardLoader::read(uint16_t* out, size_t n) {
    size_t done = 0;
    while (done < n && token_cursor_ < num_tokens_) {
        const size_t need = 2 * (n - done);
        if (buf_valid_ - buf_pos_ < need) refill();
        if (buf_valid_ - buf_pos_ < 2) break;

        const size_t avail_tokens = (buf_valid_ - buf_pos_) / 2;
        const size_t k = std::min({avail_tokens, n - done,
                                   static_cast<size_t>(num_tokens_ - token_cursor_)});
        std::memcpy(out + done, buf_ + buf_pos_, k * 2);
        buf_pos_ += k * 2;
        token_cursor_ += k;
        done += k;
    }
    return done;
}

void MMapShardLoader::reset() {
    if (map_) {
        ::munmap(map_, map_len_);
        map_ = nullptr;
        map_len_ = 0;
        map_cursor_ = 0;
    }
    buf_pos_ = 0;
    buf_valid_ = 0;
    fill_token_ = 0;
    token_cursor_ = 0;
    map_next();
}

}  // namespace picohop
