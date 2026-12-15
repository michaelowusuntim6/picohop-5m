#pragma once

#include "model.hpp"

#include <cstddef>
#include <vector>

namespace picohop {

// Hand-written reverse-mode training engine. Forward saves Q/K/V/O and the
// per-query logsumexp; attention backward recomputes scores in 32-query tiles
// (flash-attention pattern) instead of storing an S x S matrix.
class Trainer {
public:
    struct LayerGrad {
        std::vector<float> attn_norm, q_norm, k_norm, ffn_norm;
        std::vector<float> wq, wk, wv, wo, w_alpha, w_beta, w_gate, w_up, w_down;
        bool has_kv = false;
        bool has_gla = false;
    };

    bool load(const std::string& path, int threads = 1);
    void set_threads(int threads, const std::vector<int> cpus = {});

    // Forward with sampled-candidate cross-entropy, then analytic backward.
    // Returns the scalar mean loss. Gradients accumulate in grads/emb_grad.
    float forward_backward(const uint16_t* tokens, int S,
                           const std::vector<uint16_t>& candidates,
                           bool do_backward = true);

    void zero_grads();
    const std::vector<float>& debug_last_hidden() const { return debug_hidden_; }
    const std::vector<std::vector<float>>& debug_layers() const { return debug_layers_; }
    const std::vector<float>& debug_xn() const { return debug_xn_; }
    const std::vector<float>& debug_q() const { return debug_q_; }
    const std::vector<float>& debug_o() const { return debug_o_; }
    const std::vector<float>& debug_x1() const { return debug_x1_; }
    const std::vector<float>& debug_xf() const { return debug_xf_; }
    const std::vector<float>& debug_act() const { return debug_act_; }
    const std::vector<float>& debug_down() const { return debug_down_; }
    const std::vector<float>& debug_x() const { return debug_x_; }
    // Rebuild the transposed weight copies after a parameter perturbation.
    void refresh_transposed();
    Model& model() { return model_; }
    std::vector<float>& emb_grad() { return emb_grad_; }
    std::vector<float>& final_norm_grad() { return final_norm_grad_; }
    std::vector<LayerGrad>& grads() { return grads_; }

private:
    struct Acts {
        std::vector<float> x, xn, inv_attn;
        std::vector<float> qraw, qnorm, qfinal, inv_q;
        std::vector<float> kraw, ksrc, krd, inv_ks, inv_kr;
        std::vector<float> kfinal, kpair, v;
        std::vector<float> o, lse, x1, xf, inv_ffn, gate, up, actv, down, y, inv_final;
        std::vector<float> alpha, beta, dalpha, dbeta;  // GLA global pairs
        std::vector<float> dk_pair_accum, dv_pair_accum;
    };

    static void rms_forward(const float* x, const float* g, float* y, float* inv,
                            int rows, int n, float eps);
    static void rms_backward(const float* dy, const float* x, const float* inv,
                             const float* g, float* dx, float* dg, int rows, int n);
    void rope_forward(float* v, int S, int hd) const;
    void rope_backward(const float* din, float* out, int S, int hd) const;
    void rope_forward_heads(float* v, int S, int nheads, int hd) const;
    void rope_backward_heads(const float* din, float* out, int S, int nheads, int hd) const;

    Model model_;
    std::vector<Acts> acts_;
    std::vector<float> cos_, sin_;
    std::vector<float> emb_grad_;
    std::vector<float> final_norm_grad_;
    std::vector<LayerGrad> grads_;
    std::vector<float> debug_hidden_;
    std::vector<std::vector<float>> debug_layers_;
    std::vector<float> debug_xn_, debug_q_, debug_o_, debug_x1_, debug_xf_, debug_act_, debug_down_, debug_x_;
};

}  // namespace picohop
