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
    size_t start = b.size();
    for (uint32_t i = 0; i < n; ++i) put_f32(b, ones ? 1.0f : nd(rng));
    while (b.size() % 64) b.push_back(0);
    (void)start;
}

// Mini model: L=4, D=64, F=128, Hq=2 (hd=32), V=256, S=32.
void write_mini_model(const std::string& path, uint32_t layers = 4) {
    std::mt19937 rng(7);
    std::vector<uint8_t> h;
    h.reserve(256);
    put_u32(h, 0x354D4C53); put_u32(h, 1); put_u32(h, 0);
    uint32_t vals[9] = {256, 64, layers, 2, 1, 128, 4096, 512, 2};
    for (uint32_t v : vals) put_u32(h, v);
    put_f32(h, 500000.0f); put_f32(h, 1e-6f);
    put_u32(h, 0x00CCCCCC); put_u32(h, 1); put_u32(h, 1); put_u32(h, 0);
    put_u32(h, 0); put_u32(h, 448);
    h.resize(256, 0);
    std::vector<uint8_t> b = h;
    put_tensor(b, rng, 256 * 64, 0.02f, false);   // embeddings
    put_tensor(b, rng, 64, 1.0f, true);           // final_norm
    for (uint32_t l = 0; l < layers; ++l) {
        put_tensor(b, rng, 64, 1.0f, true);        // attn_norm
        put_tensor(b, rng, 32, 1.0f, true);        // q_norm
        put_tensor(b, rng, 32, 1.0f, true);        // k_norm
        put_tensor(b, rng, 64 * 64, 0.02f, false); // wq
        if (l % 2 == 0) {
            put_tensor(b, rng, 32 * 64, 0.02f, false);
            put_tensor(b, rng, 32 * 64, 0.02f, false);
        }
        put_tensor(b, rng, 64 * 64, 0.02f, false); // wo
        put_tensor(b, rng, 64, 1.0f, true);        // ffn_norm
        put_tensor(b, rng, 128 * 64, 0.02f, false);
        put_tensor(b, rng, 128 * 64, 0.02f, false);
        put_tensor(b, rng, 64 * 128, 0.02f, false);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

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
    // final_norm has no parameter slot in Trainer; skip it (fixed for this test).
    for (size_t l = 0; l < W.layers.size(); ++l) {
        auto& w = W.layers[l]; auto& g = gr[l];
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
    for (int t = 0; t < S; ++t) { tokens[static_cast<size_t>(t)] = static_cast<uint16_t>(tokd(rng)); }
    for (int t = 0; t < S; ++t) {
        if (!seen[tokens[static_cast<size_t>(t)]]) {
            seen[tokens[static_cast<size_t>(t)]] = true;
            cand.push_back(tokens[static_cast<size_t>(t)]);
        }
    }
    for (int v = 0; v < vocab && static_cast<int>(cand.size()) < 96; ++v) {
        if (!seen[v]) { cand.push_back(static_cast<uint16_t>(v)); seen[v] = true; }
    }

    tr.zero_grads();
    std::printf("  [%s] starting analytic pass\n", label); std::fflush(stdout);
    const float loss = tr.forward_backward(tokens.data(), S, cand, true);
    std::printf("  [%s] analytic done\n", label); std::fflush(stdout);
    auto all = refs(tr);
    std::vector<size_t> chosen;
    // At least five parameters from each parameter type.
    std::vector<std::string> types;
    for (const auto& a : all) {
        if (std::find(types.begin(), types.end(), a.name) == types.end()) types.push_back(a.name);
    }
    for (const auto& ty : types) {
        int taken = 0;
        for (size_t i = 0; i < all.size() && taken < 6; ++i) {
            if (all[i].name == ty) { chosen.push_back(i); ++taken; }
        }
    }
    const int want = std::min(nparams, static_cast<int>(all.size()));
    while (static_cast<int>(chosen.size()) < want) {
        size_t i = static_cast<size_t>(rng() % all.size());
        if (std::find(chosen.begin(), chosen.end(), i) == chosen.end()) chosen.push_back(i);
    }

    const float eps = 1e-2f;
    float max_rel = 0.0f;
    for (size_t ci : chosen) {
        std::printf("  [%s] param %zu/%zu\n", label, ci, chosen.size()); std::fflush(stdout);
        const ParamRef& p = all[ci];
        const float orig = *p.p;
        const float analytic = *p.g;
        *p.p = orig + eps;
        tr.refresh_transposed();
        const float lp = tr.forward_backward(tokens.data(), S, cand, false);
        *p.p = orig - eps;
        tr.refresh_transposed();
        const float lm = tr.forward_backward(tokens.data(), S, cand, false);
        *p.p = orig;
        tr.refresh_transposed();
        const float numeric = (lp - lm) / (2.0f * eps);
        const float rel = std::fabs(analytic - numeric) / (std::fabs(analytic) + 1e-8f);
        std::printf("    %-12s rel %.3g (a=%.5g n=%.5g)\n", p.name.c_str(), rel, analytic, numeric);
        if (rel > max_rel) {
            max_rel = rel;
            std::printf("  worst so far: %s analytic %.6g numeric %.6g rel %.3g\n",
                        p.name.c_str(), analytic, numeric, rel);
        }
    }
    const bool ok = max_rel < 1e-4f && std::isfinite(loss);
    std::printf("[%s] %s: loss %.6f, max_rel_error %.3e over %zu params, %zu types\n",
                ok ? "PASS" : "FAIL", label, loss, max_rel, chosen.size(), types.size());
    return ok;
}

}  // namespace

int main() {
    const std::string mini = "/tmp/opencode/mini_model.bin";
    write_mini_model(mini, 2);
    bool ok = run_check(mini, 50, 32, 256, "mini L=2");
    ok = run_check(mini, 50, 32, 256, "mini L=2") && ok;
    write_mini_model(mini, 4);
    ok = run_check(mini, 50, 32, 256, "small config (L=4,D=64,V=256,S=32)") && ok;
    ok = run_check("/tmp/opencode/test_model.bin", 20, 32, 4096, "full model (L=24,D=128,S=32)") && ok;
    std::printf("%s\n", ok ? "ALL TESTS PASSED" : "TESTS FAILED");
    return ok ? 0 : 1;
}
