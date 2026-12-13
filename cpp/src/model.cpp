#include "model.hpp"

#include "fp8_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace picohop {
namespace {

uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rd_u64(const uint8_t* p) {
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x |= static_cast<uint64_t>(p[i]) << (8 * i);
    return x;
}

float rd_f32(const uint8_t* p) {
    float f;
    std::memcpy(&f, p, 4);
    return f;
}

uint32_t align64(uint32_t x) { return (x + 63u) / 64u * 64u; }

class TensorReader {
public:
    TensorReader(const uint8_t* p, uint32_t dtype) : p_(p), dtype_(dtype) {}

    void read(uint32_t n, bool force_f32, std::vector<float>& out) {
        out.resize(n);
        const uint32_t elem = (force_f32 || dtype_ == 0) ? 4u : 2u;
        for (uint32_t i = 0; i < n; ++i) {
            if (elem == 4) {
                out[i] = rd_f32(p_ + static_cast<size_t>(i) * 4);
            } else {
                uint16_t h;
                std::memcpy(&h, p_ + static_cast<size_t>(i) * 2, 2);
                out[i] = half_to_float(h);
            }
        }
        p_ += align64(n * elem);
    }

private:
    const uint8_t* p_;
    uint32_t dtype_;
};

}  // namespace

bool Model::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 256) return false;
    f.seekg(0);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    f.read(reinterpret_cast<char*>(data.data()), sz);
    if (!f) return false;

    ModelHeader& h = w_.header;
    h.magic = rd_u32(data.data() + 0x00);
    h.version = rd_u32(data.data() + 0x04);
    h.dtype = rd_u32(data.data() + 0x08);
    h.vocab_size = rd_u32(data.data() + 0x0C);
    h.d_model = rd_u32(data.data() + 0x10);
    h.n_layers = rd_u32(data.data() + 0x14);
    h.n_q_heads = rd_u32(data.data() + 0x18);
    h.n_kv_heads = rd_u32(data.data() + 0x1C);
    h.d_ff = rd_u32(data.data() + 0x20);
    h.max_seq_len = rd_u32(data.data() + 0x24);
    h.swa_window = rd_u32(data.data() + 0x28);
    h.kv_share_factor = rd_u32(data.data() + 0x2C);
    h.rope_theta = rd_f32(data.data() + 0x30);
    h.rms_norm_eps = rd_f32(data.data() + 0x34);
    h.global_layer_mask = rd_u32(data.data() + 0x38);
    h.tie_embeddings = rd_u32(data.data() + 0x3C);
    h.use_csa2 = rd_u32(data.data() + 0x40);
    h.use_fp8_kv = rd_u32(data.data() + 0x44);
    h.use_q8_local_kv = rd_u32(data.data() + 0x48);
    h.fp8_e4m3_max = rd_u32(data.data() + 0x4C);
    h.total_params = rd_u64(data.data() + 0x50);

    if (h.magic != 0x354D4C53u || h.version != 1) return false;  // "SLM5"
    if (h.dtype > 1 || h.vocab_size == 0 || h.d_model == 0 || h.n_layers == 0) return false;
    if (h.n_q_heads == 0 || h.n_kv_heads != 1 || h.d_ff == 0) return false;
    if (h.max_seq_len == 0 || h.swa_window == 0) return false;

    TensorReader r(data.data() + 256, h.dtype);
    r.read(h.vocab_size * h.d_model, false, w_.tok_embeddings);
    r.read(h.d_model, true, w_.final_norm);

    w_.layers.clear();
    w_.layers.reserve(h.n_layers);
    for (uint32_t l = 0; l < h.n_layers; ++l) {
        LayerWeights lw;
        lw.has_kv = (l % 2 == 0);
        r.read(h.d_model, true, lw.attn_norm);
        r.read(h.head_dim(), true, lw.q_norm);
        r.read(h.head_dim(), true, lw.k_norm);
        r.read(h.d_model * h.d_model, false, lw.wq);
        if (lw.has_kv) {
            r.read(h.head_dim() * h.d_model, false, lw.wk);
            r.read(h.head_dim() * h.d_model, false, lw.wv);
        }
        r.read(h.d_model * h.d_model, false, lw.wo);
        r.read(h.d_model, true, lw.ffn_norm);
        r.read(h.d_ff * h.d_model, false, lw.w_gate);
        r.read(h.d_ff * h.d_model, false, lw.w_up);
        r.read(h.d_model * h.d_ff, false, lw.w_down);
        w_.layers.push_back(std::move(lw));
    }

    HybridKVCache::Config kcfg;
    kcfg.head_dim = h.head_dim();
    kcfg.max_seq_len = h.max_seq_len;
    kcfg.swa_window = h.swa_window;
    kcfg.use_fp8_kv = h.use_fp8_kv != 0;
    kv_ = HybridKVCache(kcfg);

    const uint32_t D = h.d_model;
    const uint32_t H = h.n_q_heads * h.head_dim();
    x_.assign(D, 0.0f); xn_.assign(D, 0.0f); xf_.assign(D, 0.0f);
    q_.assign(H, 0.0f); kraw_.assign(h.head_dim(), 0.0f); vraw_.assign(h.head_dim(), 0.0f);
    ksrc_.assign(h.head_dim(), 0.0f); krd_.assign(h.head_dim(), 0.0f);
    o_.assign(H, 0.0f); xb_.assign(D, 0.0f);
    gate_.assign(h.d_ff, 0.0f); up_.assign(h.d_ff, 0.0f); downin_.assign(h.d_ff, 0.0f);
    scores_.assign(H * h.max_seq_len, 0.0f);
    kvec_.assign(h.head_dim(), 0.0f); vvec_.assign(h.head_dim(), 0.0f);
    ybuf_.assign(D, 0.0f);

    build_rope_tables();
    reset();
    return true;
}

void Model::build_rope_tables() {
    const ModelHeader& h = w_.header;
    const uint32_t T = h.max_seq_len;
    const uint32_t hd = h.head_dim();
    const uint32_t npairs = hd / 2;
    rope_cos_.assign(static_cast<size_t>(T) * npairs, 0.0f);
    rope_sin_.assign(static_cast<size_t>(T) * npairs, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < npairs; ++i) {
            const double freq = std::pow(static_cast<double>(h.rope_theta),
                                         -2.0 * static_cast<double>(i) / static_cast<double>(hd));
            const double angle = static_cast<double>(t) * freq;
            rope_cos_[static_cast<size_t>(t) * npairs + i] = static_cast<float>(std::cos(angle));
            rope_sin_[static_cast<size_t>(t) * npairs + i] = static_cast<float>(std::sin(angle));
        }
    }
}

void Model::reset() {
    std::fill(x_.begin(), x_.end(), 0.0f);
    // The KV cache has no explicit counter; callers drive absolute positions.
}

void Model::rmsnorm(const float* x, const float* g, float* out, uint32_t n) const {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    ss = ss / static_cast<float>(n) + w_.header.rms_norm_eps;
    const float inv = 1.0f / std::sqrt(ss);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * g[i];
}

void Model::apply_rope(float* v, uint32_t pos) const {
    const uint32_t hd = w_.header.head_dim();
    const uint32_t npairs = hd / 2;
    if (pos >= w_.header.max_seq_len) return;
    const float* c = rope_cos_.data() + static_cast<size_t>(pos) * npairs;
    const float* s = rope_sin_.data() + static_cast<size_t>(pos) * npairs;
    for (uint32_t i = 0; i < npairs; ++i) {
        const float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i]     = a * c[i] - b * s[i];
        v[2 * i + 1] = a * s[i] + b * c[i];
    }
}

void Model::matvec(const float* w, uint32_t rows, uint32_t cols,
                   const float* x, float* y) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = w + static_cast<size_t>(r) * cols;
        float sum = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) sum += row[c] * x[c];
        y[r] = sum;
    }
}

bool Model::step(uint16_t token, uint32_t pos, float* logits) {
    const ModelHeader& h = w_.header;
    if (token >= h.vocab_size || pos >= h.max_seq_len) return false;

    const uint32_t D = h.d_model;
    const uint32_t H = h.n_q_heads * h.head_dim();
    const uint32_t hd = h.head_dim();

    // Embed the token directly from the tied embedding matrix.
    const float* etok = w_.tok_embeddings.data() + static_cast<size_t>(token) * D;
    std::copy(etok, etok + D, x_.begin());

    for (uint32_t l = 0; l < h.n_layers; ++l) {
        const LayerWeights& lw = w_.layers[l];

        // Step 1: pre-attention RMSNorm.
        rmsnorm(x_.data(), lw.attn_norm.data(), xn_.data(), D);

        // Step 2: query projection, QK-Norm (RMSNorm) then RoPE.
        matvec(lw.wq.data(), H, D, xn_.data(), q_.data());
        for (uint32_t hhead = 0; hhead < h.n_q_heads; ++hhead) {
            float* qh = q_.data() + hhead * hd;
            rmsnorm(qh, lw.q_norm.data(), qh, hd);
            apply_rope(qh, pos);
        }

        const bool even = (l % 2 == 0);
        const bool global_pair = ((l / 2) % 2 == 1);

        // Step 3: only even layers compute K/V. Store two finalized keys
        // (one per layer of the pair) plus the shared value.
        if (even) {
            matvec(lw.wk.data(), hd, D, xn_.data(), kraw_.data());
            matvec(lw.wv.data(), hd, D, xn_.data(), vraw_.data());
            rmsnorm(kraw_.data(), lw.k_norm.data(), ksrc_.data(), hd);
            apply_rope(ksrc_.data(), pos);
            // The odd layer's k_norm is applied here, to the SAME raw key.
            rmsnorm(kraw_.data(), w_.layers[l + 1].k_norm.data(), krd_.data(), hd);
            apply_rope(krd_.data(), pos);
            if (global_pair) {
                kv_.write_global(pos, kv_.global_slot_for_layer(l),
                                 ksrc_.data(), krd_.data(), vraw_.data());
            } else {
                kv_.write_local(pos, kv_.local_slot_for_layer(l),
                                ksrc_.data(), krd_.data(), vraw_.data());
            }
        }

        uint32_t slot;
        uint32_t which;
        if (global_pair) {
            slot = kv_.global_slot_for_layer(l);
            which = even ? HybridKVCache::K_SOURCE : HybridKVCache::K_READER;
        } else {
            slot = kv_.local_slot_for_layer(l);
            which = even ? HybridKVCache::K_SOURCE : HybridKVCache::K_READER;
        }

        // Step 4: causal MQA. K is read once per position and shared by heads.
        const uint32_t lo = global_pair ? 0u : (pos >= h.swa_window - 1 ? pos - (h.swa_window - 1) : 0u);
        const uint32_t len = pos - lo + 1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (uint32_t j = lo; j <= pos; ++j) {
            if (!global_pair && !kv_.local_in_window(j, pos)) continue;
            if (global_pair) kv_.read_global(j, slot, which, kvec_.data());
            else kv_.read_local(j, slot, which, kvec_.data());
            const uint32_t idx = j - lo;
            for (uint32_t hhead = 0; hhead < h.n_q_heads; ++hhead) {
                const float* qh = q_.data() + hhead * hd;
                float s = 0.0f;
                for (uint32_t i = 0; i < hd; ++i) s += qh[i] * kvec_[i];
                scores_[static_cast<size_t>(hhead) * h.max_seq_len + idx] = s * scale;
            }
        }
        for (uint32_t hhead = 0; hhead < h.n_q_heads; ++hhead) {
            float* sc = scores_.data() + static_cast<size_t>(hhead) * h.max_seq_len;
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t k = 0; k < len; ++k) mx = std::max(mx, sc[k]);
            float denom = 0.0f;
            for (uint32_t k = 0; k < len; ++k) { sc[k] = std::exp(sc[k] - mx); denom += sc[k]; }
            for (uint32_t k = 0; k < len; ++k) sc[k] /= denom;
        }
        std::fill(o_.begin(), o_.end(), 0.0f);
        for (uint32_t j = lo; j <= pos; ++j) {
            if (!global_pair && !kv_.local_in_window(j, pos)) continue;
            if (global_pair) kv_.read_global(j, slot, HybridKVCache::VALUE, vvec_.data());
            else kv_.read_local(j, slot, HybridKVCache::VALUE, vvec_.data());
            const uint32_t idx = j - lo;
            for (uint32_t hhead = 0; hhead < h.n_q_heads; ++hhead) {
                const float a = scores_[static_cast<size_t>(hhead) * h.max_seq_len + idx];
                float* oh = o_.data() + hhead * hd;
                for (uint32_t i = 0; i < hd; ++i) oh[i] += a * vvec_[i];
            }
        }
        matvec(lw.wo.data(), D, H, o_.data(), xb_.data());
        for (uint32_t i = 0; i < D; ++i) x_[i] += xb_[i];

        // Step 5: pre-FFN RMSNorm + SwiGLU.
        rmsnorm(x_.data(), lw.ffn_norm.data(), xf_.data(), D);
        matvec(lw.w_gate.data(), h.d_ff, D, xf_.data(), gate_.data());
        matvec(lw.w_up.data(), h.d_ff, D, xf_.data(), up_.data());
        for (uint32_t i = 0; i < h.d_ff; ++i) {
            const float g = gate_[i];
            downin_[i] = (g / (1.0f + std::exp(-g))) * up_[i];
        }
        matvec(lw.w_down.data(), D, h.d_ff, downin_.data(), xb_.data());
        for (uint32_t i = 0; i < D; ++i) x_[i] += xb_[i];
    }

    // Step 6: final RMSNorm and tied output projection.
    rmsnorm(x_.data(), w_.final_norm.data(), ybuf_.data(), D);
    matvec(w_.tok_embeddings.data(), h.vocab_size, D, ybuf_.data(), logits);
    return true;
}

bool Model::forward(const uint16_t* tokens, size_t n, float* logits) {
    if (n == 0 || n > w_.header.max_seq_len) return false;
    reset();
    for (size_t t = 0; t < n; ++t) {
        if (!step(tokens[t], static_cast<uint32_t>(t), logits)) return false;
    }
    return true;
}

}  // namespace picohop
