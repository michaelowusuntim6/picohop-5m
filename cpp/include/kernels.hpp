#pragma once

#include <cstddef>

namespace picohop {

// y = RMSNorm(x + residual, gamma); *inv receives 1/sqrt(mean + eps).
void rmsnorm_add(const float* x, const float* residual, const float* gamma,
                 float* y, float* inv, int n, float eps);

// out[i] = SiLU(gate[i]) * up[i]  (one pass, no intermediate SiLU buffer).
void swiglu_act(const float* gate, const float* up, float* out, int n);

// Backward of the above: dg = dh*up*SiLU'(gate), du = dh*SiLU(gate).
void swiglu_backward(const float* gate, const float* up, const float* dh,
                     float* dg, float* du, int n);

// Gated linear attention (GLA), one KV head-group shared by Hq query heads.
//   S_t = diag(alpha_t) S_{t-1} + (beta_t * k_t) v_t^T   (S is hd x hd)
//   y_t[h] = S_t^T q_t[h]
// states_prev stores S_{t-1} for every step (needed by the backward dalpha).
void gla_forward(const float* q, const float* k, const float* v,
                 const float* alpha, const float* beta, int S, int Hq, int hd,
                 float* y, float* states_prev);

void gla_backward(const float* q, const float* k, const float* v,
                  const float* alpha, const float* beta, const float* dy,
                  const float* states_prev, int S, int Hq, int hd,
                  float* dq, float* dk, float* dv, float* dalpha, float* dbeta);

// Inference variant: carries `state` (hd*hd floats) across calls and does not
// save the per-step history. S=1 is a single decode step; S>1 is a fresh
// prefill from the caller-reset state.
void gla_forward_state(const float* q, const float* k, const float* v,
                       const float* alpha, const float* beta, int S, int Hq,
                       int hd, float* state, float* y);

// Numerically stable fused softmax + cross-entropy: returns -log p[target].
float softmax_ce(const float* logits, int n, int target);

// AdamW with bias correction and decoupled weight decay, one pass.
void adamw_step(float* theta, float* m, float* v, const float* g, size_t n,
                float lr, float beta1, float beta2, float eps,
                float weight_decay, int step);

}  // namespace picohop
