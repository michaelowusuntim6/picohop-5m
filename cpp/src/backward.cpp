#include "backward.hpp"

#include "gemm.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <immintrin.h>
#ifdef PROFILE_TRAIN
#include <chrono>
#include <cstdio>
#endif

namespace picohop {
namespace {

#ifdef PROFILE_TRAIN
struct ProfAcc { double sec[16] = {}; long n[16] = {}; };
inline ProfAcc& prof_acc() { static ProfAcc a; return a; }
static const char* const kProfNames[16] = {
    "fwd qkv/norm/rope", "fwd GLA", "fwd softmax attn", "fwd wo+ffn",
    "fwd loss", "bwd ffn", "bwd wo", "bwd softmax attn", "bwd GLA",
    "bwd qkv/wgrad", "bwd loss", "unused", "unused", "unused", "unused", "unused"};
using ProfClock = std::chrono::steady_clock;
inline void prof_add(int i, ProfClock::time_point t0) {
    auto& a = prof_acc();
    a.sec[i] += std::chrono::duration<double>(ProfClock::now() - t0).count();
    ++a.n[i];
}
struct ProfReport {
    ~ProfReport() {
        auto& a = prof_acc();
        std::fprintf(stderr, "\n[PROFILE_TRAIN] section totals (one thread):\n");
        double tot = 0.0;
        for (int i = 0; i < 16; ++i) tot += a.sec[i];
        for (int i = 0; i < 11; ++i) {
            if (a.n[i] == 0) continue;
            std::fprintf(stderr, "  %-20s %8.3f s  %5.1f%%  (%ld calls, %.3f ms each)\n",
                         kProfNames[i], a.sec[i],
                         100.0 * a.sec[i] / (tot > 0 ? tot : 1.0), a.n[i],
                         1000.0 * a.sec[i] / a.n[i]);
        }
        std::fprintf(stderr, "  %-20s %8.3f s\n", "sum of sections", tot);
    }
};
static ProfReport g_prof_report;
#define PROF_NOW() ProfClock::now()
#define PROF_ADD(i, t0) prof_add((i), (t0))
#else
#define PROF_NOW() 0
#define PROF_ADD(i, t0) ((void)0)
#endif

void transpose(const float* src, float* dst, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[static_cast<size_t>(j) * rows + i] = src[static_cast<size_t>(i) * cols + j];
        }
    }
}

void weight_grad(float* dW, const float* dY, const float* X,
                 int rows, int cols, int S, std::vector<float>& tmp) {
    tmp.resize(static_cast<size_t>(rows) * S);
    transpose(dY, tmp.data(), S, rows);
    gemm(dW, tmp.data(), X, rows, cols, S);
}

}  // namespace

void Trainer::rms_forward(const float* x, const float* g, float* y, float* inv,
                          int rows, int n, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * n;
        float* yr = y + static_cast<size_t>(r) * n;
        float ss = 0;
        for (int i = 0; i < n; ++i) ss += xr[i] * xr[i];
        const float iv = 1.0f / std::sqrt(ss / n + eps);
        inv[r] = iv;
        for (int i = 0; i < n; ++i) yr[i] = xr[i] * iv * g[i];
    }
}

void Trainer::rms_backward(const float* dy, const float* x, const float* inv,
                           const float* g, float* dx, float* dg, int rows, int n) {
    std::vector<float> dgacc(static_cast<size_t>(n), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * n;
        const float* dr = dy + static_cast<size_t>(r) * n;
        float* out = dx + static_cast<size_t>(r) * n;
        const float iv = inv[r];
        float dot = 0;
        for (int i = 0; i < n; ++i) dot += dr[i] * g[i] * xr[i];
        const float c = dot * iv * iv * iv / static_cast<float>(n);
        for (int i = 0; i < n; ++i) {
            out[i] = dr[i] * g[i] * iv - xr[i] * c;
            dgacc[static_cast<size_t>(i)] += dr[i] * xr[i] * iv;
        }
    }
    if (dg) std::copy(dgacc.begin(), dgacc.end(), dg);
}

void Trainer::rope_forward_heads(float* v, int S, int nheads, int hd) const {
    for (int q = 0; q < nheads; ++q) {
        for (int t = 0; t < S; ++t) {
            const int np = hd / 2;
            for (int i = 0; i < np; ++i) {
                const float c = cos_[static_cast<size_t>(t) * np + i];
                const float s = sin_[static_cast<size_t>(t) * np + i];
                float* p = v + static_cast<size_t>(t) * nheads * hd + q * hd + 2 * i;
                const float a = p[0], b = p[1];
                p[0] = a * c - b * s;
                p[1] = a * s + b * c;
            }
        }
    }
}

void Trainer::rope_backward_heads(const float* din, float* out, int S, int nheads, int hd) const {
    for (int q = 0; q < nheads; ++q) {
        for (int t = 0; t < S; ++t) {
            const int np = hd / 2;
            for (int i = 0; i < np; ++i) {
                const float c = cos_[static_cast<size_t>(t) * np + i];
                const float s = sin_[static_cast<size_t>(t) * np + i];
                const float* p = din + static_cast<size_t>(t) * nheads * hd + q * hd + 2 * i;
                float* o = out + static_cast<size_t>(t) * nheads * hd + q * hd + 2 * i;
                o[0] = p[0] * c + p[1] * s;
                o[1] = -p[0] * s + p[1] * c;
            }
        }
    }
}

void Trainer::rope_forward(float* v, int S, int hd) const {
    const int np = hd / 2;
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < np; ++i) {
            const float c = cos_[static_cast<size_t>(t) * np + i];
            const float s = sin_[static_cast<size_t>(t) * np + i];
            float* p = v + static_cast<size_t>(t) * hd + 2 * i;
            const float a = p[0], b = p[1];
            p[0] = a * c - b * s;
            p[1] = a * s + b * c;
        }
    }
}

void Trainer::rope_backward(const float* din, float* out, int S, int hd) const {
    const int np = hd / 2;
    for (int t = 0; t < S; ++t) {
        for (int i = 0; i < np; ++i) {
            const float c = cos_[static_cast<size_t>(t) * np + i];
            const float s = sin_[static_cast<size_t>(t) * np + i];
            const float* p = din + static_cast<size_t>(t) * hd + 2 * i;
            float* o = out + static_cast<size_t>(t) * hd + 2 * i;
            o[0] = p[0] * c + p[1] * s;
            o[1] = -p[0] * s + p[1] * c;
        }
    }
}

bool Trainer::load(const std::string& path, int threads) {
    if (!model_.load(path)) return false;
    model_.set_threads(threads);
    const ModelHeader& h = model_.header();
    const int T = static_cast<int>(h.max_seq_len);
    const int np = static_cast<int>(h.head_dim()) / 2;
    cos_.resize(static_cast<size_t>(T) * np);
    sin_.resize(static_cast<size_t>(T) * np);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < np; ++i) {
            const double freq = std::pow(static_cast<double>(h.rope_theta),
                                         -2.0 * i / static_cast<double>(h.head_dim()));
            const double a = t * freq;
            cos_[static_cast<size_t>(t) * np + i] = static_cast<float>(std::cos(a));
            sin_[static_cast<size_t>(t) * np + i] = static_cast<float>(std::sin(a));
        }
    }
    acts_.resize(h.n_layers);
    zero_grads();
    return true;
}

void Trainer::set_threads(int n, const std::vector<int> cpus) { model_.set_threads(n, cpus); }

void Trainer::refresh_transposed() {
    ModelWeights& W = model_.weights();
    const auto& h = model_.header();
    transpose(W.tok_embeddings.data(), W.tok_embeddings_t.data(),
              static_cast<int>(h.vocab_size), static_cast<int>(h.d_model));
    for (auto& lw : W.layers) {
        transpose(lw.wq.data(), lw.wq_t.data(),
                  static_cast<int>(h.d_model), static_cast<int>(h.d_model));
        if (lw.has_kv) {
            transpose(lw.wk.data(), lw.wk_t.data(),
                      static_cast<int>(h.head_dim()), static_cast<int>(h.d_model));
            transpose(lw.wv.data(), lw.wv_t.data(),
                      static_cast<int>(h.head_dim()), static_cast<int>(h.d_model));
        }
        transpose(lw.wo.data(), lw.wo_t.data(),
                  static_cast<int>(h.d_model), static_cast<int>(h.d_model));
        if (lw.has_gla) {
            transpose(lw.w_alpha.data(), lw.walpha_t.data(),
                      static_cast<int>(h.head_dim()), static_cast<int>(h.d_model));
            transpose(lw.w_beta.data(), lw.wbeta_t.data(),
                      static_cast<int>(h.head_dim()), static_cast<int>(h.d_model));
        }
        transpose(lw.w_gate.data(), lw.wgate_t.data(),
                  static_cast<int>(h.d_ff), static_cast<int>(h.d_model));
        transpose(lw.w_up.data(), lw.wup_t.data(),
                  static_cast<int>(h.d_ff), static_cast<int>(h.d_model));
        transpose(lw.w_down.data(), lw.wdown_t.data(),
                  static_cast<int>(h.d_model), static_cast<int>(h.d_ff));
    }
}

void Trainer::zero_grads() {
    const ModelHeader& h = model_.header();
    ModelWeights& w = model_.weights();
    emb_grad_.assign(w.tok_embeddings.size(), 0.0f);
    grads_.resize(h.n_layers);
    for (uint32_t l = 0; l < h.n_layers; ++l) {
        LayerGrad& g = grads_[l];
        LayerWeights& lw = w.layers[l];
        g.has_kv = lw.has_kv;
        g.has_gla = lw.has_gla;
        if (lw.has_gla) {
            g.w_alpha.assign(lw.w_alpha.size(), 0.0f);
            g.w_beta.assign(lw.w_beta.size(), 0.0f);
        }
        g.attn_norm.assign(lw.attn_norm.size(), 0.0f);
        g.q_norm.assign(lw.q_norm.size(), 0.0f);
        g.k_norm.assign(lw.k_norm.size(), 0.0f);
        g.ffn_norm.assign(lw.ffn_norm.size(), 0.0f);
        g.wq.assign(lw.wq.size(), 0.0f);
        if (lw.has_kv) { g.wk.assign(lw.wk.size(), 0.0f); g.wv.assign(lw.wv.size(), 0.0f); }
        g.wo.assign(lw.wo.size(), 0.0f);
        g.w_gate.assign(lw.w_gate.size(), 0.0f);
        g.w_up.assign(lw.w_up.size(), 0.0f);
        g.w_down.assign(lw.w_down.size(), 0.0f);
    }
}

float Trainer::forward_backward(const uint16_t* tokens, int S,
                                const std::vector<uint16_t>& candidates,
                                bool do_backward) {
    const ModelHeader& h = model_.header();
    ModelWeights& W = model_.weights();
    const int D = static_cast<int>(h.d_model);
    const int Hq = static_cast<int>(h.n_q_heads);
    const int HH = static_cast<int>(h.n_q_heads * h.head_dim());
    const int hd = static_cast<int>(h.head_dim());
    const int F = static_cast<int>(h.d_ff);
    const int C = static_cast<int>(candidates.size());
    const float eps = h.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    ThreadPool* pool = model_.pool();

    std::vector<float> x(static_cast<size_t>(S) * D);
    for (int t = 0; t < S; ++t) {
        const float* e = W.tok_embeddings.data() + static_cast<size_t>(tokens[t]) * D;
        std::copy(e, e + D, x.begin() + static_cast<size_t>(t) * D);
    }

    for (uint32_t l = 0; l < h.n_layers; ++l) {
        LayerWeights& lw = W.layers[l];
        Acts& a = acts_[l];
        auto pt = PROF_NOW();
        a.x = x;
        a.xn.resize(x.size()); a.inv_attn.resize(S);
        rms_forward(x.data(), lw.attn_norm.data(), a.xn.data(), a.inv_attn.data(), S, D, eps);

        a.qraw.resize(static_cast<size_t>(S) * HH);
        gemm(a.qraw.data(), a.xn.data(), lw.wq_t.data(), S, HH, D);
        a.qnorm = a.qraw;
        a.inv_q.resize(static_cast<size_t>(S) * Hq);
        for (int t = 0; t < S; ++t) {
            for (int q = 0; q < Hq; ++q) {
                float* v = a.qnorm.data() + static_cast<size_t>(t) * HH + q * hd;
                float iv = 0;
                rms_forward(v, lw.q_norm.data(), v, &iv, 1, hd, eps);
                a.inv_q[static_cast<size_t>(t) * Hq + q] = iv;
            }
        }
        a.qfinal = a.qnorm;
        rope_forward_heads(a.qfinal.data(), S, Hq, hd);

        const bool even = (l % 2 == 0);
        const bool global_pair = ((l / 2) % 2 == 1);
        if (even) {
            a.kraw.resize(static_cast<size_t>(S) * hd);
            a.v.resize(static_cast<size_t>(S) * hd);
            gemm(a.kraw.data(), a.xn.data(), lw.wk_t.data(), S, hd, D);
            gemm(a.v.data(), a.xn.data(), lw.wv_t.data(), S, hd, D);
            a.ksrc.resize(a.kraw.size()); a.krd.resize(a.kraw.size());
            a.inv_ks.resize(S); a.inv_kr.resize(S);
            rms_forward(a.kraw.data(), lw.k_norm.data(), a.ksrc.data(), a.inv_ks.data(), S, hd, eps);
            rms_forward(a.kraw.data(), W.layers[l + 1].k_norm.data(),
                        a.krd.data(), a.inv_kr.data(), S, hd, eps);
            rope_forward(a.ksrc.data(), S, hd);
            rope_forward(a.krd.data(), S, hd);
            a.kfinal = a.ksrc;
            a.kpair = a.krd;
            acts_[l + 1].kfinal = a.krd;  // reader's finalized key
            acts_[l + 1].v = a.v;         // shared value
            (void)global_pair;
        }
        PROF_ADD(0, pt); pt = PROF_NOW();

        a.o.assign(static_cast<size_t>(S) * HH, 0.0f);
        if (global_pair && h.use_gla) {
            // GLA on the global pairs: pair-shared sigmoid gates, per-layer
            // 32x32 state. Local SWA pairs keep softmax below.
            const LayerWeights& gl = even ? lw : W.layers[l - 1];
            a.alpha.resize(static_cast<size_t>(S) * hd);
            a.beta.resize(static_cast<size_t>(S) * hd);
            gemm(a.alpha.data(), a.xn.data(), gl.walpha_t.data(), S, hd, D);
            gemm(a.beta.data(), a.xn.data(), gl.wbeta_t.data(), S, hd, D);
            for (size_t i = 0; i < a.alpha.size(); ++i) {
                a.alpha[i] = 1.0f / (1.0f + std::exp(-a.alpha[i]));
                a.beta[i] = 1.0f / (1.0f + std::exp(-a.beta[i]));
            }
            std::vector<float> state(static_cast<size_t>(hd) * hd, 0.0f);
            gla_forward_state(a.qfinal.data(), a.kfinal.data(), a.v.data(),
                              a.alpha.data(), a.beta.data(), S, Hq, hd,
                              state.data(), a.o.data());
        } else {
        // Attention with saved lse; no S x S matrix.
        a.lse.resize(static_cast<size_t>(S) * Hq);
        // Training keeps K/V in plain float arrays: the FP8/FP16 KV cache is an
        // inference feature and quantization must not enter the gradient path.
        auto attend_range = [&](int qb, int qe) {
            thread_local std::vector<float> p;
            for (int q = qb; q < qe; ++q) {
                for (int t = 0; t < S; ++t) {
                    const int lo = global_pair ? 0
                        : std::max(0, t - static_cast<int>(h.swa_window) + 1);
                    const float* qi = a.qfinal.data() + static_cast<size_t>(t) * HH + q * hd;
                    // AVX1 dot (hd==32). Preload qi to avoid reloading per j.
                    const __m256 qi0 = _mm256_loadu_ps(qi);
                    const __m256 qi1 = _mm256_loadu_ps(qi + 8);
                    const __m256 qi2 = _mm256_loadu_ps(qi + 16);
                    const __m256 qi3 = _mm256_loadu_ps(qi + 24);
                    auto dotq = [&](const float* kj) -> float {
                        __m256 acc = _mm256_mul_ps(qi0, _mm256_loadu_ps(kj));
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(qi1, _mm256_loadu_ps(kj + 8)));
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(qi2, _mm256_loadu_ps(kj + 16)));
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(qi3, _mm256_loadu_ps(kj + 24)));
                        __m128 lo4 = _mm256_castps256_ps128(acc);
                        __m128 hi4 = _mm256_extractf128_ps(acc, 1);
                        __m128 s4 = _mm_add_ps(lo4, hi4);
                        s4 = _mm_hadd_ps(s4, s4);
                        s4 = _mm_hadd_ps(s4, s4);
                        return _mm_cvtss_f32(s4);
                    };
                    p.resize(static_cast<size_t>(t - lo + 1));
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int j = lo; j <= t; ++j) {
                        const float* kj = a.kfinal.data() + static_cast<size_t>(j) * hd;
                        const float sc = dotq(kj) * scale;
                        p[static_cast<size_t>(j - lo)] = sc;
                        mx = std::max(mx, sc);
                    }
                    float sum = 0;
                    for (int j = lo; j <= t; ++j) {
                        const float w = std::exp(p[static_cast<size_t>(j - lo)] - mx);
                        p[static_cast<size_t>(j - lo)] = w;
                        sum += w;
                    }
                    a.lse[static_cast<size_t>(t) * Hq + q] = mx + std::log(sum);
                    float* oi = a.o.data() + static_cast<size_t>(t) * HH + q * hd;
                    const float inv_sum = 1.0f / sum;
                    __m256 o0 = _mm256_loadu_ps(oi);
                    __m256 o1 = _mm256_loadu_ps(oi + 8);
                    __m256 o2 = _mm256_loadu_ps(oi + 16);
                    __m256 o3 = _mm256_loadu_ps(oi + 24);
                    for (int j = lo; j <= t; ++j) {
                        const float alpha = p[static_cast<size_t>(j - lo)] * inv_sum;
                        const float* vj = a.v.data() + static_cast<size_t>(j) * hd;
                        const __m256 av = _mm256_set1_ps(alpha);
                        o0 = _mm256_add_ps(o0, _mm256_mul_ps(av, _mm256_loadu_ps(vj)));
                        o1 = _mm256_add_ps(o1, _mm256_mul_ps(av, _mm256_loadu_ps(vj + 8)));
                        o2 = _mm256_add_ps(o2, _mm256_mul_ps(av, _mm256_loadu_ps(vj + 16)));
                        o3 = _mm256_add_ps(o3, _mm256_mul_ps(av, _mm256_loadu_ps(vj + 24)));
                    }
                    _mm256_storeu_ps(oi, o0);
                    _mm256_storeu_ps(oi + 8, o1);
                    _mm256_storeu_ps(oi + 16, o2);
                    _mm256_storeu_ps(oi + 24, o3);
                }
            }
        };
        if (pool && S >= 128) pool->parallel_for(Hq, attend_range);
        else attend_range(0, Hq);
        }  // end softmax branch
        PROF_ADD((global_pair && h.use_gla) ? 1 : 2, pt); pt = PROF_NOW();

        a.x1.resize(x.size());
        gemm(a.x1.data(), a.o.data(), lw.wo_t.data(), S, D, HH);
        for (size_t i = 0; i < x.size(); ++i) a.x1[i] += x[i];

        a.xf.resize(x.size()); a.inv_ffn.resize(S);
        rms_forward(a.x1.data(), lw.ffn_norm.data(), a.xf.data(), a.inv_ffn.data(), S, D, eps);
        a.gate.resize(static_cast<size_t>(S) * F);
        a.up.resize(static_cast<size_t>(S) * F);
        a.actv.resize(static_cast<size_t>(S) * F);
        a.down.resize(x.size());
        gemm(a.gate.data(), a.xf.data(), lw.wgate_t.data(), S, F, D);
        gemm(a.up.data(), a.xf.data(), lw.wup_t.data(), S, F, D);
        swiglu_act(a.gate.data(), a.up.data(), a.actv.data(), S * F);
        gemm(a.down.data(), a.actv.data(), lw.wdown_t.data(), S, D, F);
        x = a.x1;
        for (size_t i = 0; i < x.size(); ++i) x[i] += a.down[i];
        if (debug_layers_.size() == h.n_layers) debug_layers_[l] = x;
        else debug_layers_.push_back(x);
        PROF_ADD(3, pt);
    }

    auto pt_loss = PROF_NOW();
    std::vector<float> yfinal(x.size()), invfinal(S);
    rms_forward(x.data(), W.final_norm.data(), yfinal.data(), invfinal.data(), S, D, eps);
    debug_hidden_ = yfinal;

    // Sampled-candidate logits and loss.
    std::vector<float> cw(static_cast<size_t>(C) * D);
    for (int c = 0; c < C; ++c) {
        std::copy(W.tok_embeddings.data() + static_cast<size_t>(candidates[c]) * D,
                  W.tok_embeddings.data() + (static_cast<size_t>(candidates[c]) + 1) * D,
                  cw.begin() + static_cast<size_t>(c) * D);
    }
    // cw is [C, D]; the projection needs B as [K=D, N=C], i.e. cw transposed.
    std::vector<float> cwt(static_cast<size_t>(D) * C);
    for (int c = 0; c < C; ++c) {
        for (int d = 0; d < D; ++d) cwt[static_cast<size_t>(d) * C + c] = cw[static_cast<size_t>(c) * D + d];
    }
    std::vector<float> logits(static_cast<size_t>(S) * C);
    gemm(logits.data(), yfinal.data(), cwt.data(), S, C, D);
    float loss = 0;
    std::vector<float> probs(static_cast<size_t>(S) * C);
    for (int t = 0; t < S; ++t) {
        const uint16_t target = tokens[(t + 1) % S];
        float mx = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < C; ++c) mx = std::max(mx, logits[static_cast<size_t>(t) * C + c]);
        float sum = 0;
        for (int c = 0; c < C; ++c) {
            probs[static_cast<size_t>(t) * C + c] = std::exp(logits[static_cast<size_t>(t) * C + c] - mx);
            sum += probs[static_cast<size_t>(t) * C + c];
        }
        for (int c = 0; c < C; ++c) probs[static_cast<size_t>(t) * C + c] /= sum;
        int ti = -1;
        for (int c = 0; c < C; ++c) if (candidates[c] == target) { ti = c; break; }
        // -log p_target = logsumexp(z) - z_target, computed stably as
        // mx + log(sum exp(z_j - mx)) - z_target.
        const float target_logit = (ti >= 0) ? logits[static_cast<size_t>(t) * C + ti]
                                             : static_cast<float>(target);
        loss += mx + std::log(sum) - target_logit;
    }
    loss /= static_cast<float>(S);
    PROF_ADD(4, pt_loss);
    if (!do_backward) return loss;

    // ---- Backward ------------------------------------------------------
    auto pt_bwd = PROF_NOW();
    std::vector<float> dlogits(static_cast<size_t>(S) * C, 0.0f);
    for (int t = 0; t < S; ++t) {
        const uint16_t target = tokens[(t + 1) % S];
        const float* y = yfinal.data() + static_cast<size_t>(t) * D;
        for (int c = 0; c < C; ++c) {
            float p = probs[static_cast<size_t>(t) * C + c];
            if (candidates[c] == target) p -= 1.0f;
            const float w = p / static_cast<float>(S);
            dlogits[static_cast<size_t>(t) * C + c] = w;
            // Tied output projection: EVERY candidate row receives a gradient.
            float* ge = emb_grad_.data() + static_cast<size_t>(candidates[c]) * D;
            for (int i = 0; i < D; ++i) ge[i] += w * y[i];
        }
    }
    std::vector<float> dy(static_cast<size_t>(S) * D);
    // dY = dlogits @ Wcand  (Wcand row-major [C,D])
    gemm(dy.data(), dlogits.data(), cw.data(), S, D, C);
    std::vector<float> dy_final(static_cast<size_t>(S) * D);
    final_norm_grad_.assign(D, 0.0f);
    rms_backward(dy.data(), x.data(), invfinal.data(), W.final_norm.data(),
                 dy_final.data(), final_norm_grad_.data(), S, D);

    std::vector<float> tmp;
    std::vector<float> dcur = dy_final;  // gradient wrt current layer output
    PROF_ADD(10, pt_bwd);
    for (int l = static_cast<int>(h.n_layers) - 1; l >= 0; --l) {
        LayerWeights& lw = W.layers[static_cast<size_t>(l)];
        LayerGrad& g = grads_[static_cast<size_t>(l)];
        Acts& a = acts_[static_cast<size_t>(l)];
        const bool even = (l % 2 == 0);
        const bool global_pair = ((l / 2) % 2 == 1);
        auto pt = PROF_NOW();
        // FFN backward
        weight_grad(g.w_down.data(), dcur.data(), a.actv.data(), D, F, S, tmp);
        std::vector<float> dh(static_cast<size_t>(S) * F);
        gemm(dh.data(), dcur.data(), lw.w_down.data(), S, F, D);
        std::vector<float> dg(static_cast<size_t>(S) * F), du(static_cast<size_t>(S) * F);
        swiglu_backward(a.gate.data(), a.up.data(), dh.data(), dg.data(), du.data(), S * F);
        weight_grad(g.w_gate.data(), dg.data(), a.xf.data(), F, D, S, tmp);
        weight_grad(g.w_up.data(), du.data(), a.xf.data(), F, D, S, tmp);
        std::vector<float> dxf(static_cast<size_t>(S) * D);
        gemm(dxf.data(), dg.data(), lw.w_gate.data(), S, D, F);
        std::vector<float> add(static_cast<size_t>(S) * D);
        gemm(add.data(), du.data(), lw.w_up.data(), S, D, F);
        for (size_t i = 0; i < dxf.size(); ++i) dxf[i] += add[i];
        std::vector<float> dx1(static_cast<size_t>(S) * D);
        rms_backward(dxf.data(), a.x1.data(), a.inv_ffn.data(), lw.ffn_norm.data(),
                     dx1.data(), g.ffn_norm.data(), S, D);
        PROF_ADD(5, pt); pt = PROF_NOW();

        // Attention residual gradient
        std::vector<float> dattn(static_cast<size_t>(S) * D);
        for (size_t i = 0; i < dattn.size(); ++i) dattn[i] = dcur[i] + dx1[i];
        weight_grad(g.wo.data(), dattn.data(), a.o.data(), D, HH, S, tmp);
        std::vector<float> doatt(static_cast<size_t>(S) * HH);
        gemm(doatt.data(), dattn.data(), lw.wo.data(), S, HH, D);
        PROF_ADD(6, pt); pt = PROF_NOW();

        std::vector<float> dq(static_cast<size_t>(S) * HH, 0.0f);
        std::vector<float> dkself(static_cast<size_t>(S) * hd, 0.0f);
        std::vector<float> dvself(static_cast<size_t>(S) * hd, 0.0f);
        std::vector<float> dga, dgb;  // GLA gate contributions to dxn
        if (global_pair && h.use_gla) {
            // Backward of the recurrence. S_{t-1} history is recomputed here
            // instead of being stored for all 12 global layers (16 MB each at
            // 4K context); the recurrence forward is only O(S*hd^2).
            const LayerWeights& gl = even ? lw : W.layers[l - 1];
            std::vector<float> states(static_cast<size_t>(S) * hd * hd);
            std::vector<float> ytmp(static_cast<size_t>(S) * HH);
            gla_forward(a.qfinal.data(), a.kfinal.data(), a.v.data(),
                        a.alpha.data(), a.beta.data(), S, Hq, hd,
                        ytmp.data(), states.data());
            a.dalpha.assign(a.alpha.size(), 0.0f);
            a.dbeta.assign(a.beta.size(), 0.0f);
            gla_backward(a.qfinal.data(), a.kfinal.data(), a.v.data(),
                         a.alpha.data(), a.beta.data(), doatt.data(),
                         states.data(), S, Hq, hd, dq.data(), dkself.data(),
                         dvself.data(), a.dalpha.data(), a.dbeta.data());
            // Chain the sigmoid: d(pre-activation) = d(alpha) * alpha*(1-alpha).
            for (size_t i = 0; i < a.alpha.size(); ++i) {
                a.dalpha[i] *= a.alpha[i] * (1.0f - a.alpha[i]);
                a.dbeta[i] *= a.beta[i] * (1.0f - a.beta[i]);
            }
            // Gates are pair-shared: both the Source (even) and Reader (odd)
            // layer accumulate into the Source layer's gradient, so use a
            // temporary and add (weight_grad overwrites its output).
            LayerGrad& gg = grads_[static_cast<size_t>(even ? l : l - 1)];
            std::vector<float> dWtmp(static_cast<size_t>(hd) * D);
            weight_grad(dWtmp.data(), a.dalpha.data(), a.xn.data(), hd, D, S, tmp);
            for (size_t i = 0; i < dWtmp.size(); ++i) gg.w_alpha[i] += dWtmp[i];
            weight_grad(dWtmp.data(), a.dbeta.data(), a.xn.data(), hd, D, S, tmp);
            for (size_t i = 0; i < dWtmp.size(); ++i) gg.w_beta[i] += dWtmp[i];
            dga.resize(static_cast<size_t>(S) * D);
            dgb.resize(static_cast<size_t>(S) * D);
            gemm(dga.data(), a.dalpha.data(), gl.w_alpha.data(), S, D, hd);
            gemm(dgb.data(), a.dbeta.data(), gl.w_beta.data(), S, D, hd);
            PROF_ADD(8, pt); pt = PROF_NOW();
        } else {
        // Per-head dK/dV buffers avoid cross-thread races; reduced afterwards.
        std::vector<std::vector<float>> dk_head(static_cast<size_t>(Hq),
                                               std::vector<float>(static_cast<size_t>(S) * hd, 0.0f));
        std::vector<std::vector<float>> dv_head(static_cast<size_t>(Hq),
                                               std::vector<float>(static_cast<size_t>(S) * hd, 0.0f));
        auto attend_bwd_range = [&](int qb, int qe) {
        for (int q = qb; q < qe; ++q) {
            float* dkself = dk_head[static_cast<size_t>(q)].data();
            float* dvself = dv_head[static_cast<size_t>(q)].data();
            for (int t = 0; t < S; ++t) {
                const int lo = ((l / 2) % 2 == 1) ? 0
                    : std::max(0, t - static_cast<int>(h.swa_window) + 1);
                const float* qi = a.qfinal.data() + static_cast<size_t>(t) * HH + q * hd;
                const float* doi = doatt.data() + static_cast<size_t>(t) * HH + q * hd;
                const float* oi = a.o.data() + static_cast<size_t>(t) * HH + q * hd;
                const __m256 qi0 = _mm256_loadu_ps(qi);
                const __m256 qi1 = _mm256_loadu_ps(qi + 8);
                const __m256 qi2 = _mm256_loadu_ps(qi + 16);
                const __m256 qi3 = _mm256_loadu_ps(qi + 24);
                const __m256 do0 = _mm256_loadu_ps(doi);
                const __m256 do1 = _mm256_loadu_ps(doi + 8);
                const __m256 do2 = _mm256_loadu_ps(doi + 16);
                const __m256 do3 = _mm256_loadu_ps(doi + 24);
                auto dot4 = [&](const __m256& a0, const __m256& a1, const __m256& a2, const __m256& a3,
                                const float* b) -> float {
                    __m256 acc = _mm256_mul_ps(a0, _mm256_loadu_ps(b));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a1, _mm256_loadu_ps(b + 8)));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a2, _mm256_loadu_ps(b + 16)));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a3, _mm256_loadu_ps(b + 24)));
                    __m128 lo4 = _mm256_castps256_ps128(acc);
                    __m128 hi4 = _mm256_extractf128_ps(acc, 1);
                    __m128 s4 = _mm_add_ps(lo4, hi4);
                    s4 = _mm_hadd_ps(s4, s4);
                    s4 = _mm_hadd_ps(s4, s4);
                    return _mm_cvtss_f32(s4);
                };
                float Di = dot4(do0, do1, do2, do3, oi);
                float* dqi = dq.data() + static_cast<size_t>(t) * HH + q * hd;
                const float lse = a.lse[static_cast<size_t>(t) * Hq + q];
                __m256 dq0 = _mm256_loadu_ps(dqi);
                __m256 dq1 = _mm256_loadu_ps(dqi + 8);
                __m256 dq2 = _mm256_loadu_ps(dqi + 16);
                __m256 dq3 = _mm256_loadu_ps(dqi + 24);
                for (int j = lo; j <= t; ++j) {
                    const float* kj = a.kfinal.data() + static_cast<size_t>(j) * hd;
                    const float* vj = a.v.data() + static_cast<size_t>(j) * hd;
                    const float p = std::exp(dot4(qi0, qi1, qi2, qi3, kj) * scale - lse);
                    const float ds = p * (dot4(do0, do1, do2, do3, vj) - Di);
                    float* dkj = dkself + static_cast<size_t>(j) * hd;
                    float* dvj = dvself + static_cast<size_t>(j) * hd;
                    const __m256 sds = _mm256_set1_ps(scale * ds);
                    const __m256 pv = _mm256_set1_ps(p);
                    // unrolled for hd==32
                    __m256 kv = _mm256_loadu_ps(kj);      __m256 qv = _mm256_loadu_ps(qi);
                    __m256 dkv = _mm256_loadu_ps(dkj);    __m256 dov = _mm256_loadu_ps(doi);
                    __m256 dvv = _mm256_loadu_ps(dvj);
                    dq0 = _mm256_add_ps(dq0, _mm256_mul_ps(sds, kv));
                    _mm256_storeu_ps(dkj, _mm256_add_ps(dkv, _mm256_mul_ps(sds, qv)));
                    _mm256_storeu_ps(dvj, _mm256_add_ps(dvv, _mm256_mul_ps(pv, dov)));

                    kv = _mm256_loadu_ps(kj + 8);  qv = _mm256_loadu_ps(qi + 8);
                    dkv = _mm256_loadu_ps(dkj + 8); dov = _mm256_loadu_ps(doi + 8);
                    dvv = _mm256_loadu_ps(dvj + 8);
                    dq1 = _mm256_add_ps(dq1, _mm256_mul_ps(sds, kv));
                    _mm256_storeu_ps(dkj + 8, _mm256_add_ps(dkv, _mm256_mul_ps(sds, qv)));
                    _mm256_storeu_ps(dvj + 8, _mm256_add_ps(dvv, _mm256_mul_ps(pv, dov)));

                    kv = _mm256_loadu_ps(kj + 16); qv = _mm256_loadu_ps(qi + 16);
                    dkv = _mm256_loadu_ps(dkj + 16); dov = _mm256_loadu_ps(doi + 16);
                    dvv = _mm256_loadu_ps(dvj + 16);
                    dq2 = _mm256_add_ps(dq2, _mm256_mul_ps(sds, kv));
                    _mm256_storeu_ps(dkj + 16, _mm256_add_ps(dkv, _mm256_mul_ps(sds, qv)));
                    _mm256_storeu_ps(dvj + 16, _mm256_add_ps(dvv, _mm256_mul_ps(pv, dov)));

                    kv = _mm256_loadu_ps(kj + 24); qv = _mm256_loadu_ps(qi + 24);
                    dkv = _mm256_loadu_ps(dkj + 24); dov = _mm256_loadu_ps(doi + 24);
                    dvv = _mm256_loadu_ps(dvj + 24);
                    dq3 = _mm256_add_ps(dq3, _mm256_mul_ps(sds, kv));
                    _mm256_storeu_ps(dkj + 24, _mm256_add_ps(dkv, _mm256_mul_ps(sds, qv)));
                    _mm256_storeu_ps(dvj + 24, _mm256_add_ps(dvv, _mm256_mul_ps(pv, dov)));
                }
                _mm256_storeu_ps(dqi, dq0);
                _mm256_storeu_ps(dqi + 8, dq1);
                _mm256_storeu_ps(dqi + 16, dq2);
                _mm256_storeu_ps(dqi + 24, dq3);
            }
        }
        };
        if (pool && S >= 128) pool->parallel_for(Hq, attend_bwd_range);
        else attend_bwd_range(0, Hq);

        for (int q = 0; q < Hq; ++q) {
            for (size_t i = 0; i < dkself.size(); ++i) {
                dkself[i] += dk_head[static_cast<size_t>(q)][i];
                dvself[i] += dv_head[static_cast<size_t>(q)][i];
            }
        }
        PROF_ADD(7, pt); pt = PROF_NOW();
        }  // end softmax backward branch

        // Q: RoPE + QK-norm backward.
        std::vector<float> dqinv(static_cast<size_t>(S) * HH, 0.0f);
        rope_backward_heads(dq.data(), dqinv.data(), S, Hq, hd);
        std::vector<float> dqraw(static_cast<size_t>(S) * HH);
        std::vector<float> dqg(static_cast<size_t>(hd), 0.0f);
        for (int t = 0; t < S; ++t) {
            for (int q = 0; q < Hq; ++q) {
                const size_t off = static_cast<size_t>(t) * HH + q * hd;
                float dgq[32];
                rms_backward(dqinv.data() + off, a.qraw.data() + off,
                             &a.inv_q[static_cast<size_t>(t) * Hq + q],
                             lw.q_norm.data(), dqraw.data() + off, dgq, 1, hd);
                for (int i = 0; i < hd; ++i) dqg[static_cast<size_t>(i)] += dgq[i];
            }
        }
        for (size_t i = 0; i < dqg.size(); ++i) g.q_norm[i] += dqg[i];

        std::vector<float> dxn(static_cast<size_t>(S) * D);
        gemm(dxn.data(), dqraw.data(), lw.wq.data(), S, D, HH);
        if (!dga.empty()) {
            for (size_t i = 0; i < dxn.size(); ++i) dxn[i] += dga[i] + dgb[i];
        }
        weight_grad(g.wq.data(), dqraw.data(), a.xn.data(), HH, D, S, tmp);

        // K/V gradients: reader contributions accumulate into the source.
        if (l % 2 == 1) {
            Acts& src = acts_[static_cast<size_t>(l - 1)];
            if (src.dk_pair_accum.empty()) {
                src.dk_pair_accum.assign(static_cast<size_t>(S) * hd, 0.0f);
                src.dv_pair_accum.assign(static_cast<size_t>(S) * hd, 0.0f);
            }
            // Store the Reader's gradient in FINAL-key space: its k_norm
            // differs from the Source's, so they must be inverted separately.
            for (size_t i = 0; i < dkself.size(); ++i) src.dk_pair_accum[i] += dkself[i];
            for (size_t i = 0; i < dvself.size(); ++i) src.dv_pair_accum[i] += dvself[i];
        } else {
            std::vector<float> dvtot = dvself;
            Acts& self = acts_[static_cast<size_t>(l)];
            std::vector<float> dkpair;
            if (!self.dk_pair_accum.empty()) {
                dkpair = self.dk_pair_accum;
                for (size_t i = 0; i < dvtot.size(); ++i) dvtot[i] += self.dv_pair_accum[i];
                self.dk_pair_accum.clear(); self.dv_pair_accum.clear();
            }
            std::vector<float> dkinv_self(static_cast<size_t>(S) * hd);
            std::vector<float> dkinv_pair(static_cast<size_t>(S) * hd, 0.0f);
            rope_backward(dkself.data(), dkinv_self.data(), S, hd);
            if (!dkpair.empty()) rope_backward(dkpair.data(), dkinv_pair.data(), S, hd);
            std::vector<float> dkraw(static_cast<size_t>(S) * hd, 0.0f);
            std::vector<float> tmpk(static_cast<size_t>(S) * hd);
            for (int t = 0; t < S; ++t) {
                const size_t off = static_cast<size_t>(t) * hd;
                float dg0[32], dg1[32];
                rms_backward(dkinv_self.data() + off, a.kraw.data() + off, &a.inv_ks[t],
                             lw.k_norm.data(), tmpk.data() + off, dg0, 1, hd);
                for (int i = 0; i < hd; ++i) {
                    dkraw[off + static_cast<size_t>(i)] += tmpk[off + static_cast<size_t>(i)];
                    g.k_norm[static_cast<size_t>(i)] += dg0[i];
                }
                if (!dkpair.empty()) {
                    rms_backward(dkinv_pair.data() + off, a.kraw.data() + off, &a.inv_kr[t],
                                 W.layers[static_cast<size_t>(l) + 1].k_norm.data(),
                                 tmpk.data() + off, dg1, 1, hd);
                    for (int i = 0; i < hd; ++i) {
                        dkraw[off + static_cast<size_t>(i)] += tmpk[off + static_cast<size_t>(i)];
                    }
                    (void)dg1;  // reader k_norm is fixed: no parameter update
                }
            }
            weight_grad(g.wk.data(), dkraw.data(), a.xn.data(), hd, D, S, tmp);
            weight_grad(g.wv.data(), dvtot.data(), a.xn.data(), hd, D, S, tmp);
            std::vector<float> add(static_cast<size_t>(S) * D);
            gemm(add.data(), dkraw.data(), lw.wk.data(), S, D, hd);
            for (size_t i = 0; i < dxn.size(); ++i) dxn[i] += add[i];
            gemm(add.data(), dvtot.data(), lw.wv.data(), S, D, hd);
            for (size_t i = 0; i < dxn.size(); ++i) dxn[i] += add[i];
        }

        std::vector<float> dnorm(static_cast<size_t>(S) * D);
        rms_backward(dxn.data(), a.x.data(), a.inv_attn.data(), lw.attn_norm.data(),
                     dnorm.data(), g.attn_norm.data(), S, D);
        // x1 = x + Attention(norm1(x)): the residual path x -> x1 contributes
        // dattn directly, in addition to the gradient through norm1.
        dcur.resize(static_cast<size_t>(S) * D);
        for (size_t i = 0; i < dcur.size(); ++i) dcur[i] = dattn[i] + dnorm[i];
        PROF_ADD(9, pt);
    }

    // Tied embedding input gradient.
    // dcur is the gradient wrt x of layer 0 (embedding output).
    for (int t = 0; t < S; ++t) {
        float* ge = emb_grad_.data() + static_cast<size_t>(tokens[t]) * D;
        const float* d = dcur.data() + static_cast<size_t>(t) * D;
        for (int i = 0; i < D; ++i) ge[i] += d[i];
    }
    return loss;
}

}  // namespace picohop
