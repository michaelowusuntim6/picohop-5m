// Finite-difference gradient gate for the hand-written backward pass.
//
// The analytic gradients come from Trainer (float32, the production engine).
// The numerical reference is an *independent* double-precision forward pass
// implemented here, because a float32 loss quantizes central differences to
// ~2.4e-4 absolute (one ulp of the loss divided by 2*eps), which makes a 1e-4
// relative test meaningless. The reference mirrors the documented forward
// (ARCHITECTURE.md section 3) with plain scalar loops.
#include "backward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace picohop;
using vec = std::vector<double>;

void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_f32(std::vector<uint8_t>& b, float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    put_u32(b, u);
}
void put_tensor(std::vector<uint8_t>& b, std::mt19937& rng, uint32_t n, float scale, bool ones) {
    std::normal_distribution<float> nd(0.0f, scale);
    for (uint32_t i = 0; i < n; ++i) put_f32(b, ones ? 1.0f : nd(rng));
    while (b.size() % 64) b.push_back(0);
}

// Mini model: L layers, D=64, F=128, Hq=2 (hd=32), V=256.
void write_mini_model(const std::string& path, uint32_t layers = 4) {
    std::mt19937 rng(7);
    std::vector<uint8_t> h;
    h.reserve(256);
    put_u32(h, 0x354D4C53); put_u32(h, 1); put_u32(h, 0);
    const uint32_t vals[9] = {256, 64, layers, 2, 1, 128, 4096, 512, 2};
    for (uint32_t v : vals) put_u32(h, v);
    put_f32(h, 500000.0f); put_f32(h, 1e-6f);
    put_u32(h, 0x00CCCCCC); put_u32(h, 1); put_u32(h, 1); put_u32(h, 0);
    put_u32(h, 0); put_u32(h, 448);
    h.resize(256, 0);
    std::vector<uint8_t> b = h;
    put_tensor(b, rng, 256 * 64, 0.02f, false);
    put_tensor(b, rng, 64, 1.0f, true);
    for (uint32_t l = 0; l < layers; ++l) {
        put_tensor(b, rng, 64, 1.0f, true);
        put_tensor(b, rng, 32, 1.0f, true);
        put_tensor(b, rng, 32, 1.0f, true);
        put_tensor(b, rng, 64 * 64, 0.02f, false);
        if (l % 2 == 0) {
            put_tensor(b, rng, 32 * 64, 0.02f, false);
            put_tensor(b, rng, 32 * 64, 0.02f, false);
        }
        put_tensor(b, rng, 64 * 64, 0.02f, false);
        put_tensor(b, rng, 64, 1.0f, true);
        put_tensor(b, rng, 128 * 64, 0.02f, false);
        put_tensor(b, rng, 128 * 64, 0.02f, false);
        put_tensor(b, rng, 64 * 128, 0.02f, false);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// ---------------------------------------------------------------------------
// Independent double-precision reference forward (no SIMD, no Trainer code).
// ---------------------------------------------------------------------------
struct Ref {
    const ModelWeights& W;
    const ModelHeader& h;
    int S;
    std::vector<double> x, xn, q, kraw, k0, k1, v, o, x1, xf, gate, up, act, down;
    std::vector<double> cos_, sin_;
    std::vector<std::vector<double>> layer_x;
    std::vector<double> last_normed;

    Ref(const ModelWeights& w, const ModelHeader& hdr, int seq)
        : W(w), h(hdr), S(seq) {
        const int D = static_cast<int>(h.d_model);
        const int hd = static_cast<int>(h.head_dim());
        x.assign(static_cast<size_t>(S) * D, 0.0);
        const int np = hd / 2;
        cos_.assign(static_cast<size_t>(S) * np, 0.0);
        sin_.assign(static_cast<size_t>(S) * np, 0.0);
        for (int t = 0; t < S; ++t) {
            for (int i = 0; i < np; ++i) {
                const double f = std::pow(static_cast<double>(h.rope_theta),
                                          -2.0 * i / static_cast<double>(hd));
                cos_[static_cast<size_t>(t) * np + i] = std::cos(t * f);
                sin_[static_cast<size_t>(t) * np + i] = std::sin(t * f);
            }
        }
    }

    void rms(const std::vector<double>& in, const std::vector<float>& g,
             std::vector<double>& out, int rows, int n) const {
        out.resize(in.size());
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int i = 0; i < n; ++i) ss += in[static_cast<size_t>(r) * n + i] * in[static_cast<size_t>(r) * n + i];
            const double iv = 1.0 / std::sqrt(ss / n + h.rms_norm_eps);
            for (int i = 0; i < n; ++i) {
                out[static_cast<size_t>(r) * n + i] = in[static_cast<size_t>(r) * n + i] * iv * g[i];
            }
        }
    }

    // y[rows, cols] = x[rows, k] * w[cols, k]^T
    void proj(const std::vector<double>& in, const std::vector<float>& w,
              std::vector<double>& out, int rows, int cols, int k) const {
        out.assign(static_cast<size_t>(rows) * cols, 0.0);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                double s = 0;
                for (int i = 0; i < k; ++i) s += in[static_cast<size_t>(r) * k + i] * w[static_cast<size_t>(c) * k + i];
                out[static_cast<size_t>(r) * cols + c] = s;
            }
        }
    }

    void rope(std::vector<double>& vv, int rows, int nheads, int hd) const {
        const int np = hd / 2;
        for (int t = 0; t < rows; ++t) {
            for (int qh = 0; qh < nheads; ++qh) {
                for (int i = 0; i < np; ++i) {
                    const double c = cos_[static_cast<size_t>(t) * np + i];
                    const double s = sin_[static_cast<size_t>(t) * np + i];
                    double* p = vv.data() + static_cast<size_t>(t) * nheads * hd + qh * hd + 2 * i;
                    const double a = p[0], bb = p[1];
                    p[0] = a * c - bb * s;
                    p[1] = a * s + bb * c;
                }
            }
        }
    }

    double loss(const uint16_t* tokens, const std::vector<uint16_t>& cand) {
        layer_x.clear();
        const int D = static_cast<int>(h.d_model), Hq = static_cast<int>(h.n_q_heads);
        const int HH = Hq * static_cast<int>(h.head_dim()), hd = static_cast<int>(h.head_dim());
        const int F = static_cast<int>(h.d_ff);
        const double scale = 1.0 / std::sqrt(static_cast<double>(hd));

        for (int t = 0; t < S; ++t) {
            for (int d = 0; d < D; ++d) {
                x[static_cast<size_t>(t) * D + d] = W.tok_embeddings[static_cast<size_t>(tokens[t]) * D + d];
            }
        }
        std::vector<double> pair_k1, pair_v;
        for (uint32_t l = 0; l < h.n_layers; ++l) {
            const LayerWeights& lw = W.layers[l];
            rms(x, lw.attn_norm, xn, S, D);
            proj(xn, lw.wq, q, S, HH, D);
            for (int t = 0; t < S; ++t) {
                for (int qh = 0; qh < Hq; ++qh) {
                    std::vector<double> one(q.begin() + (static_cast<size_t>(t) * HH + qh * hd),
                                            q.begin() + (static_cast<size_t>(t) * HH + qh * hd) + hd);
                    std::vector<double> normed;
                    rms(one, lw.q_norm, normed, 1, hd);
                    std::copy(normed.begin(), normed.end(),
                              q.begin() + static_cast<size_t>(t) * HH + qh * hd);
                }
            }
            rope(q, S, Hq, hd);

            const bool even = (l % 2 == 0);
            const bool global_pair = ((l / 2) % 2 == 1);
            if (even) {
                proj(xn, lw.wk, kraw, S, hd, D);
                proj(xn, lw.wv, v, S, hd, D);
                rms(kraw, lw.k_norm, k0, S, hd);
                rms(kraw, W.layers[l + 1].k_norm, k1, S, hd);
                rope(k0, S, 1, hd);
                rope(k1, S, 1, hd);
                pair_k1 = k1;
                pair_v = v;
            }
            const std::vector<double>& K = even ? k0 : pair_k1;
            const std::vector<double>& V = pair_v;

            o.assign(static_cast<size_t>(S) * HH, 0.0);
            for (int t = 0; t < S; ++t) {
                const int lo = global_pair ? 0 : std::max(0, t - static_cast<int>(h.swa_window) + 1);
                for (int qh = 0; qh < Hq; ++qh) {
                    std::vector<double> s(t - lo + 1);
                    double mx = -1e300;
                    for (int j = lo; j <= t; ++j) {
                        double dot = 0;
                        for (int i = 0; i < hd; ++i) {
                            dot += q[static_cast<size_t>(t) * HH + qh * hd + i] *
                                   K[static_cast<size_t>(j) * hd + i];
                        }
                        s[j - lo] = dot * scale;
                        mx = std::max(mx, s[j - lo]);
                    }
                    double sum = 0;
                    for (auto& val : s) { val = std::exp(val - mx); sum += val; }
                    for (int j = lo; j <= t; ++j) {
                        const double a = s[j - lo] / sum;
                        for (int i = 0; i < hd; ++i) {
                            o[static_cast<size_t>(t) * HH + qh * hd + i] += a * V[static_cast<size_t>(j) * hd + i];
                        }
                    }
                }
            }
            std::vector<double> tmp;
            proj(o, lw.wo, tmp, S, D, HH);
            x1.resize(x.size());
            for (size_t i = 0; i < x.size(); ++i) x1[i] = x[i] + tmp[i];

            rms(x1, lw.ffn_norm, xf, S, D);
            proj(xf, lw.w_gate, gate, S, F, D);
            proj(xf, lw.w_up, up, S, F, D);
            act.resize(gate.size());
            for (size_t i = 0; i < gate.size(); ++i) {
                act[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
            }
            proj(act, lw.w_down, down, S, D, F);
            x = x1;
            for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
            layer_x.push_back(x);
        }

        std::vector<double> y, yf;
        rms(x, W.final_norm, yf, S, D);
        last_normed = yf;

        // Sampled candidate cross-entropy, mean over positions.
        double total = 0;
        for (int t = 0; t < S; ++t) {
            const uint16_t target = tokens[(t + 1) % S];
            std::vector<double> z(cand.size());
            double mx = -1e300;
            for (size_t c = 0; c < cand.size(); ++c) {
                double dot = 0;
                for (int d = 0; d < D; ++d) {
                    dot += yf[static_cast<size_t>(t) * D + d] *
                           W.tok_embeddings[static_cast<size_t>(cand[c]) * D + d];
                }
                z[c] = dot;
                mx = std::max(mx, dot);
            }
            int ti = -1;
            for (size_t c = 0; c < cand.size(); ++c) if (cand[c] == target) { ti = static_cast<int>(c); break; }
            const double zt = z[static_cast<size_t>(ti)];  // keep the logit
            double sum = 0;
            for (auto& val : z) sum += std::exp(val - mx);
            total += mx + std::log(sum) - zt;
        }
        return total / S;
    }
};

struct ParamRef {
    float* p;
    float* g;
    std::string name;
};

std::vector<ParamRef> refs(Trainer& tr) {
    std::vector<ParamRef> r;
    ModelWeights& W = tr.model().weights();
    auto& gr = tr.grads();
    r.push_back({W.tok_embeddings.data(), tr.emb_grad().data(), "embed"});
    for (size_t l = 0; l < W.layers.size(); ++l) {
        auto& w = W.layers[l];
        auto& g = gr[l];
        r.push_back({w.wq.data(), g.wq.data(), "wq"});
        if (w.has_kv) {
            r.push_back({w.wk.data(), g.wk.data(), "wk"});
            r.push_back({w.wv.data(), g.wv.data(), "wv"});
        }
        r.push_back({w.wo.data(), g.wo.data(), "wo"});
        r.push_back({w.w_gate.data(), g.w_gate.data(), "wgate"});
        r.push_back({w.w_up.data(), g.w_up.data(), "wup"});
        r.push_back({w.w_down.data(), g.w_down.data(), "wdown"});
        r.push_back({w.attn_norm.data(), g.attn_norm.data(), "attn_norm"});
        r.push_back({w.ffn_norm.data(), g.ffn_norm.data(), "ffn_norm"});
    }
    return r;
}

bool run_check(const std::string& path, int nparams, int S, int vocab, const char* label) {
    Trainer tr;
    if (!tr.load(path, 1)) { std::printf("[FAIL] %s: load failed\n", label); return false; }

    std::mt19937 rng(99);
    std::uniform_int_distribution<int> tokd(0, vocab - 1);
    std::vector<uint16_t> tokens(static_cast<size_t>(S));
    std::vector<uint16_t> cand;
    std::vector<bool> seen(static_cast<size_t>(vocab), false);
    for (int t = 0; t < S; ++t) tokens[static_cast<size_t>(t)] = static_cast<uint16_t>(tokd(rng));
    for (int t = 0; t < S; ++t) {
        const uint16_t v = tokens[static_cast<size_t>(t)];
        if (!seen[v]) { seen[v] = true; cand.push_back(v); }
    }
    for (int v = 0; v < vocab && static_cast<int>(cand.size()) < 96; ++v) {
        if (!seen[v]) { seen[v] = true; cand.push_back(static_cast<uint16_t>(v)); }
    }

    tr.zero_grads();
    const float loss = tr.forward_backward(tokens.data(), S, cand, true);
    auto all = refs(tr);

    std::vector<std::string> types;
    for (const auto& a : all) {
        if (std::find(types.begin(), types.end(), a.name) == types.end()) types.push_back(a.name);
    }
    std::vector<size_t> chosen;
    for (const auto& ty : types) {
        int taken = 0;
        for (size_t i = 0; i < all.size() && taken < 6; ++i) {
            if (all[i].name == ty) { chosen.push_back(i); ++taken; }
        }
    }
    const int want = std::min(nparams, static_cast<int>(all.size()));
    while (static_cast<int>(chosen.size()) < want) {
        const size_t i = static_cast<size_t>(rng() % all.size());
        if (std::find(chosen.begin(), chosen.end(), i) == chosen.end()) chosen.push_back(i);
    }

    Ref ref(tr.model().weights(), tr.model().header(), S);
    const float eps = 1e-3f;
    // Standard gradcheck criterion: |a - n| <= atol + rtol * |a|. The pure
    // relative metric is meaningless for gradients near zero, where the
    // O(eps^2) truncation error of central differences dominates.
    const double atol = 1e-5, rtol = 1e-4;
    float max_rel = 0.0f;   // among parameters with |g| > 1e-4
    double max_abs = 0.0;
    int bad = 0;
    for (size_t ci : chosen) {
        const ParamRef& p = all[ci];
        const float orig = *p.p;
        const float analytic = *p.g;
        *p.p = orig + eps;
        const double lp = ref.loss(tokens.data(), cand);
        *p.p = orig - eps;
        const double lm = ref.loss(tokens.data(), cand);
        *p.p = orig;
        const double numeric = (lp - lm) / (2.0 * eps);
        const double abs_err = std::fabs(analytic - numeric);
        max_abs = std::max(max_abs, abs_err);
        if (std::fabs(analytic) > 1e-4) {
            max_rel = std::max(max_rel, static_cast<float>(
                abs_err / (std::fabs(analytic) + 1e-8)));
        }
        if (abs_err > atol + rtol * std::fabs(analytic)) {
            ++bad;
            std::printf("       %-12s a %.6g n %.6g abs %.3g\n", p.name.c_str(),
                        analytic, numeric, abs_err);
        }
    }
    const bool ok = bad == 0 && max_rel < 1e-4f && std::isfinite(loss);
    std::printf("[%s] %s: loss %.6f, max_rel %.3e max_abs %.3e, %d/%zu over tol, "
                "%zu types\n",
                ok ? "PASS" : "FAIL", label, loss, max_rel, max_abs, bad,
                chosen.size(), types.size());
    return ok;
}

}  // namespace

int main() {
    const std::string mini = "/tmp/opencode/mini_model.bin";
    write_mini_model(mini, 2);
    bool ok = run_check(mini, 50, 32, 256, "small config (L=2,D=64,V=256,S=32)");
    write_mini_model(mini, 4);
    ok = run_check(mini, 50, 32, 256, "small config (L=4,D=64,V=256,S=32)") && ok;
    ok = run_check("/tmp/opencode/test_model.bin", 20, 32, 4096,
                   "full model (L=24,D=128,S=32)") && ok;
    std::printf("%s\n", ok ? "ALL TESTS PASSED" : "TESTS FAILED");
    return ok ? 0 : 1;
}
