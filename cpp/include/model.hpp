#pragma once

#include "kv_cache.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

#ifdef PROFILE
void dump_model_profile();
#endif

namespace picohop {

struct ModelHeader {
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t dtype = 0;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_q_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t d_ff = 0;
    uint32_t max_seq_len = 0;
    uint32_t swa_window = 0;
    uint32_t kv_share_factor = 0;
    float rope_theta = 0.0f;
    float rms_norm_eps = 0.0f;
    uint32_t global_layer_mask = 0;
    uint32_t tie_embeddings = 0;
    uint32_t use_csa2 = 0;
    uint32_t use_fp8_kv = 0;
    uint32_t use_q8_local_kv = 0;
    uint32_t fp8_e4m3_max = 0;
    uint64_t total_params = 0;
    uint32_t use_gla = 0;  // 0x58: global pairs use GLA instead of softmax

    uint32_t head_dim() const { return n_q_heads ? d_model / n_q_heads : 0; }
};

struct LayerWeights {
    std::vector<float> attn_norm, q_norm, k_norm, ffn_norm;
    std::vector<float> wq, wk, wv, wo;
    // GLA gates: present on the Source layer of each global pair and shared
    // with its Reader (the pair shares K/V already, so it shares the gates).
    std::vector<float> w_alpha, w_beta;
    std::vector<float> w_gate, w_up, w_down;
    // Transposed copies for row-major GEMM: out = X * W^T.
    std::vector<float> wq_t, wk_t, wv_t, wo_t, wgate_t, wup_t, wdown_t;
    std::vector<float> walpha_t, wbeta_t;
    bool has_kv = false;
    bool has_gla = false;  // owns w_alpha / w_beta (global Source layers)
};

struct ModelWeights {
    ModelHeader header;
    std::vector<float> tok_embeddings;  // [vocab, d_model], tied with LM head
    std::vector<float> tok_embeddings_t;
    std::vector<float> final_norm;
    std::vector<LayerWeights> layers;
};

class Model {
public:
    bool load(const std::string& path);

    // Reset KV cache and position before a fresh sequence.
    void reset();

    // Advance one token at absolute position pos; writes vocab logits for it.
    bool step(uint16_t token, uint32_t pos, float* logits);

    // Full forward over n tokens from a reset cache; returns final logits.
    bool forward(const uint16_t* tokens, size_t n, float* logits);

    // Batched, tile-parallel prefill (same math as forward, GEMM-based).
    bool forward_prefill(const uint16_t* tokens, size_t n, float* logits);

    // Persistent worker count for GEMM/attention (1 or 4 on this machine).
    // A non-empty `cpus` set pins one worker per CPU.
    void set_threads(int n, const std::vector<int> cpus = {});
    int threads() const { return pool_ ? pool_->size() : 1; }
    ThreadPool* pool() { return pool_.get(); }

    const ModelHeader& header() const { return w_.header; }
    ModelWeights& weights() { return w_; }
    const ModelWeights& weights() const { return w_; }
    const HybridKVCache& kv() const { return kv_; }

private:
    void build_rope_tables();
    void rmsnorm(const float* x, const float* g, float* out, uint32_t n) const;
    void apply_rope(float* v, uint32_t pos) const;
    static void matvec(const float* w, uint32_t rows, uint32_t cols,
                       const float* x, float* y);

    ModelWeights w_;
    HybridKVCache kv_;
    std::unique_ptr<ThreadPool> pool_;
    std::vector<float> rope_cos_, rope_sin_;

    // Reusable scratch buffers (never part of the KV budget).
    std::vector<float> x_, xn_, xf_, q_, kraw_, vraw_, ksrc_, krd_;
    std::vector<float> o_, xb_, gate_, up_, downin_, scores_, kvec_, vvec_, ybuf_;
    std::vector<float> alpha_, beta_;
    // GLA recurrent state: [n_layers, head_dim, head_dim]. Global layers only,
    // but indexed by layer id for simplicity; reset() clears it.
    std::vector<float> gla_state_;
};

}  // namespace picohop
