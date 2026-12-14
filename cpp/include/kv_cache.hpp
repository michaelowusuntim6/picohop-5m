#pragma once

#include "fp8_kv.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace picohop {

// Hybrid CSA2 KV cache: 6 FP8 global Source slots (full 4K, two finalized
// keys + one shared value per token) and 6 FP16 local SWA ring slots.
// Reader/local-odd layers allocate zero bytes: they read the second key and
// shared value from their pair's Source/even slot.
class HybridKVCache {
public:
    struct Config {
        uint32_t head_dim = 32;
        uint32_t max_seq_len = 4096;
        uint32_t swa_window = 512;
        uint32_t n_global_slots = 6;
        uint32_t n_local_slots = 6;
        bool use_fp8_kv = true;
        // GLA global pairs keep a recurrent state instead of a KV cache, so
        // skip the 6 x 4096 x 3 x 32-byte global allocation entirely.
        bool use_gla = false;
    };

    enum Which : uint32_t { K_SOURCE = 0, K_READER = 1, VALUE = 2 };

    HybridKVCache() : HybridKVCache(Config{}) {}
    explicit HybridKVCache(const Config& cfg);

    // Global Source write: stores K^(2p), K^(2p+1) and V for token t in slot s.
    void write_global(uint32_t t, uint32_t slot,
                      const float* k_source, const float* k_reader, const float* v);
    void read_global(uint32_t t, uint32_t slot, uint32_t which, float* out) const;

    // Local SWA writes wrap at swa_window tokens (ring buffer).
    void write_local(uint32_t t, uint32_t slot,
                     const float* k_source, const float* k_reader, const float* v);
    void read_local(uint32_t t, uint32_t slot, uint32_t which, float* out) const;

    bool local_in_window(uint32_t t, uint32_t current_t) const;

    size_t global_bytes() const { return global_bytes_; }
    size_t local_bytes() const { return local_bytes_; }
    size_t total_bytes() const { return global_bytes_ + local_bytes_; }
    size_t reader_global_bytes() const { return 0; }

    uint32_t global_slot_for_layer(uint32_t layer) const;
    uint32_t local_slot_for_layer(uint32_t layer) const;

    uint32_t max_seq_len() const { return cfg_.max_seq_len; }
    uint32_t swa_window() const { return cfg_.swa_window; }
    uint32_t head_dim() const { return cfg_.head_dim; }
    bool use_fp8_kv() const { return cfg_.use_fp8_kv; }

private:
    Config cfg_;
    size_t global_vec_bytes_ = FP8_VEC_BYTES;
    std::vector<std::vector<uint8_t>> global_;  // [slot][t * 3 * global_vec_bytes_]
    std::vector<std::vector<uint8_t>> local_;   // [slot][(t % W) * 192]
    size_t global_bytes_ = 0;
    size_t local_bytes_ = 0;
};

}  // namespace picohop
