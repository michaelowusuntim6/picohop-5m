#include "kv_cache.hpp"

#include "fp8_kv.hpp"

#include <cstring>

namespace picohop {
namespace {
constexpr size_t FP16_VEC_BYTES = 64;       // 32 halves
}  // namespace

HybridKVCache::HybridKVCache(const Config& cfg) : cfg_(cfg) {
    global_vec_bytes_ = cfg_.use_fp8_kv ? FP8_VEC_BYTES : FP16_VEC_BYTES;
    const size_t g_stride = 3 * global_vec_bytes_;
    const size_t l_stride = 3 * FP16_VEC_BYTES;

    global_.resize(cfg_.use_gla ? 0 : cfg_.n_global_slots);
    for (auto& s : global_) s.assign(static_cast<size_t>(cfg_.max_seq_len) * g_stride, 0);

    local_.resize(cfg_.n_local_slots);
    for (auto& s : local_) s.assign(static_cast<size_t>(cfg_.swa_window) * l_stride, 0);

    global_bytes_ = global_.empty()
        ? 0
        : static_cast<size_t>(cfg_.n_global_slots) * cfg_.max_seq_len * g_stride;
    local_bytes_ = static_cast<size_t>(cfg_.n_local_slots) * cfg_.swa_window * l_stride;
}

void HybridKVCache::write_global(uint32_t t, uint32_t slot,
                                 const float* k_source, const float* k_reader, const float* v) {
    if (global_.empty()) return;  // GLA mode: global pairs have no KV cache.
    uint8_t* base = global_[slot].data() + static_cast<size_t>(t) * 3 * global_vec_bytes_;
    const float* vecs[3] = {k_source, k_reader, v};
    for (uint32_t w = 0; w < 3; ++w) {
        uint8_t* dst = base + w * global_vec_bytes_;
        if (cfg_.use_fp8_kv) {
            fp8_quantize(vecs[w], cfg_.head_dim, dst);
        } else {
            uint16_t* h = reinterpret_cast<uint16_t*>(dst);
            for (uint32_t i = 0; i < cfg_.head_dim; ++i) h[i] = float_to_half(vecs[w][i]);
        }
    }
}

void HybridKVCache::read_global(uint32_t t, uint32_t slot, uint32_t which, float* out) const {
    if (global_.empty()) return;  // GLA mode: callers use the recurrence state.
    const uint8_t* base = global_[slot].data() + static_cast<size_t>(t) * 3 * global_vec_bytes_;
    const uint8_t* src = base + which * global_vec_bytes_;
    if (cfg_.use_fp8_kv) {
        fp8_dequantize(src, cfg_.head_dim, out);
    } else {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < cfg_.head_dim; ++i) out[i] = half_to_float(h[i]);
    }
}

void HybridKVCache::write_local(uint32_t t, uint32_t slot,
                                const float* k_source, const float* k_reader, const float* v) {
    const uint32_t idx = t % cfg_.swa_window;
    uint16_t* base = reinterpret_cast<uint16_t*>(
        local_[slot].data() + static_cast<size_t>(idx) * 3 * FP16_VEC_BYTES);
    for (uint32_t i = 0; i < cfg_.head_dim; ++i) {
        base[0 * cfg_.head_dim + i] = float_to_half(k_source[i]);
        base[1 * cfg_.head_dim + i] = float_to_half(k_reader[i]);
        base[2 * cfg_.head_dim + i] = float_to_half(v[i]);
    }
}

void HybridKVCache::read_local(uint32_t t, uint32_t slot, uint32_t which, float* out) const {
    const uint32_t idx = t % cfg_.swa_window;
    const uint16_t* base = reinterpret_cast<const uint16_t*>(
        local_[slot].data() + static_cast<size_t>(idx) * 3 * FP16_VEC_BYTES);
    for (uint32_t i = 0; i < cfg_.head_dim; ++i) {
        out[i] = half_to_float(base[which * cfg_.head_dim + i]);
    }
}

bool HybridKVCache::local_in_window(uint32_t t, uint32_t current_t) const {
    return t <= current_t && (current_t - t) < cfg_.swa_window;
}

uint32_t HybridKVCache::global_slot_for_layer(uint32_t layer) const {
    // Source layers 2,6,10,14,18,22 and Readers 3,7,11,15,19,23.
    if (layer % 4 == 2) return (layer - 2) / 4;
    if (layer % 4 == 3) return (layer - 3) / 4;
    return 0;
}

uint32_t HybridKVCache::local_slot_for_layer(uint32_t layer) const {
    return layer / 4;  // local even 0,4,..20 and local odd 1,5,..21
}

}  // namespace picohop
