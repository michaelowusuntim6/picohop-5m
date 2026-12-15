// bin/train: native C++17 training loop (forward -> loss -> backward -> AdamW).
#include "backward.hpp"
#include "kernels.hpp"
#include "mmap_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace picohop;

struct Arg {
    float lr = 3e-4f;
    float warmup = 20;
    float wd = 0.1f;
    float clip = 1.0f;
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float eps = 1e-8f;
    int steps = 200;
    int batch = 4;
    int seq = 2048;
    int threads = 4;
    int log_every = 10;
    int checkpoint_every = 500;
    int seed = 42;
    int stage = 1;
    bool smoke = false;
    bool full = false;
    bool full_softmax = false;
    bool autotune_affinity = false;
    std::string affinity;
    std::string shards;
    std::string checkpoint_dir = "checkpoints";
    std::string resume;
    std::string init;
};

struct Param {
    float* p;
    float* g;
    size_t n;
    std::vector<float> m, v;
    float wd;
};

void write_model_bin(const std::string& path, const ModelWeights& W, bool tie) {
    const ModelHeader& h = W.header;
    std::vector<uint8_t> out(256, 0);
    auto u32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
    auto f32 = [&](size_t off, float v) { std::memcpy(out.data() + off, &v, 4); };
    bool use_gla = false;
    for (const auto& lw : W.layers) use_gla |= lw.has_gla;
    // Version 2 carries the pair-shared GLA gates, so a checkpoint resumed
    // through --init/--resume keeps the trained recurrence weights.
    u32(0x00, 0x354D4C53u); u32(0x04, use_gla ? 2u : 1u); u32(0x08, 0);  // dtype 0 = FP32
    u32(0x0C, h.vocab_size); u32(0x10, h.d_model); u32(0x14, h.n_layers);
    u32(0x18, h.n_q_heads); u32(0x1C, h.n_kv_heads); u32(0x20, h.d_ff);
    u32(0x24, h.max_seq_len); u32(0x28, h.swa_window); u32(0x2C, h.kv_share_factor);
    f32(0x30, h.rope_theta); f32(0x34, h.rms_norm_eps);
    u32(0x38, h.global_layer_mask); u32(0x3C, tie ? 1u : 0u);
    u32(0x40, h.use_csa2); u32(0x44, h.use_fp8_kv); u32(0x48, h.use_q8_local_kv);
    u32(0x4C, h.fp8_e4m3_max);
    std::memcpy(out.data() + 0x50, &h.total_params, 8);
    u32(0x58, use_gla ? 1u : 0u);

    auto put = [&](const std::vector<float>& t) {
        const size_t bytes = t.size() * 4;
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(t.data()),
                   reinterpret_cast<const uint8_t*>(t.data()) + bytes);
        while (out.size() % 64) out.push_back(0);
    };
    put(W.tok_embeddings);
    put(W.final_norm);
    for (const auto& lw : W.layers) {
        put(lw.attn_norm); put(lw.q_norm); put(lw.k_norm); put(lw.wq);
        if (lw.has_kv) { put(lw.wk); put(lw.wv); }
        put(lw.wo);
        if (lw.has_gla) { put(lw.w_alpha); put(lw.w_beta); }
        put(lw.ffn_norm); put(lw.w_gate); put(lw.w_up); put(lw.w_down);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
}

}  // namespace

int main(int argc, char** argv) {
    Arg a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (k == "--shards") a.shards = next();
        else if (k == "--stage") a.stage = std::atoi(next().c_str());
        else if (k == "--batch") a.batch = std::atoi(next().c_str());
        else if (k == "--seq") a.seq = std::atoi(next().c_str());
        else if (k == "--steps") a.steps = std::atoi(next().c_str());
        else if (k == "--lr") a.lr = std::atof(next().c_str());
        else if (k == "--warmup") a.warmup = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--weight-decay") a.wd = std::atof(next().c_str());
        else if (k == "--grad-clip") a.clip = std::atof(next().c_str());
        else if (k == "--threads") a.threads = std::atoi(next().c_str());
        else if (k == "--log-every") a.log_every = std::atoi(next().c_str());
        else if (k == "--checkpoint-every") a.checkpoint_every = std::atoi(next().c_str());
        else if (k == "--checkpoint-dir") a.checkpoint_dir = next();
        else if (k == "--resume") a.resume = next();
        else if (k == "--init") a.init = next();
        else if (k == "--seed") a.seed = std::atoi(next().c_str());
        else if (k == "--full-softmax") a.full_softmax = true;
        else if (k == "--smoke") a.smoke = true;
        else if (k == "--full") a.full = true;
        else if (k == "--autotune-affinity") a.autotune_affinity = true;
        else if (k == "--affinity") a.affinity = next();
    }
    if (a.smoke) { a.steps = 5; a.checkpoint_every = 1000000; }
    if (a.stage == 2) a.seq = 4096;
    if (a.shards.empty()) {
        std::fprintf(stderr,
            "Usage: train --shards <dir|file> [--init model.bin] [--stage 1|2] [--batch 4]\n"
            "             [--seq 2048] [--steps 200] [--lr 3e-4] [--warmup 20]\n"
            "             [--weight-decay 0.1] [--grad-clip 1.0] [--threads 4]\n"
            "             [--log-every 10] [--checkpoint-every 500] [--checkpoint-dir dir]\n"
            "             [--resume ckpt] [--seed 42] [--full-softmax] [--smoke] [--full]\n"
            "             [--autotune-affinity] [--affinity NAME]\n");
        return 1;
    }

    // Resolve shard path (a directory uses its first .shard file).
    std::string shard_path = a.shards;
    if (shard_path.empty() || shard_path.back() == '/') {
        std::fprintf(stderr, "train: pass an explicit .shard file\n");
        return 1;
    }
    MMapShardLoader loader(shard_path);
    if (!loader.good()) {
        std::fprintf(stderr, "train: cannot open shard %s\n", shard_path.c_str());
        return 1;
    }

    Trainer tr;
    const std::string start_model = a.resume.empty() ? a.init : a.resume;
    if (!tr.load(start_model, a.threads)) {
        std::fprintf(stderr, "train: cannot load model %s (use --init model.bin)\n",
                     start_model.c_str());
        return 1;
    }
    const ModelHeader& h = tr.model().header();
    if (a.seq > static_cast<int>(h.max_seq_len)) {
        std::fprintf(stderr, "train: seq exceeds context\n");
        return 1;
    }

    // CPU affinity: explicit --affinity, a cached winner, or --autotune-affinity.
    const std::string affinity_path = a.checkpoint_dir + "/affinity.txt";
    if (!a.autotune_affinity && a.affinity.empty()) {
        std::ifstream in(affinity_path);
        if (in) {
            std::string name;
            if (in >> name) a.affinity = name;
        }
    }
    if (a.autotune_affinity || !a.affinity.empty()) {
        auto cands = ThreadPool::affinity_candidates(a.threads);
        auto fmt_cpus = [](const std::vector<int>& cpus) {
            std::string s = "{";
            for (size_t i = 0; i < cpus.size(); ++i) {
                if (i) s += ",";
                s += std::to_string(cpus[i]);
            }
            return s + "}";
        };
        AffinityCandidate chosen{"unpinned", a.threads, {}};
        bool have = false;
        if (!a.affinity.empty()) {
            for (const auto& c : cands) {
                if (c.name == a.affinity) { chosen = c; have = true; break; }
            }
            if (!have) {
                std::fprintf(stderr, "train: unknown affinity '%s' (available:",
                             a.affinity.c_str());
                for (const auto& c : cands) std::fprintf(stderr, " %s", c.name.c_str());
                std::fprintf(stderr, ")\n");
                return 1;
            }
        } else {
            std::vector<uint16_t> s(static_cast<size_t>(a.seq) + 1);
            std::vector<uint16_t> w(static_cast<size_t>(a.seq));
            std::vector<uint16_t> cs;
            const size_t need = std::min(s.size(), static_cast<size_t>(h.max_seq_len));
            auto one_step = [&]() -> bool {
                for (int b = 0; b < a.batch; ++b) {
                    size_t got = loader.read(s.data(), need);
                    if (got != need) {
                        loader.reset();
                        got = loader.read(s.data(), need);
                    }
                    if (got != need) return false;
                    std::copy(s.begin(), s.begin() + a.seq, w.begin());
                    cs.clear();
                    for (int t = 1; t <= a.seq; ++t) {
                        const uint16_t v = s[static_cast<size_t>(t)];
                        if (std::find(cs.begin(), cs.end(), v) == cs.end()) cs.push_back(v);
                    }
                    for (uint32_t v = 0; v < h.vocab_size && cs.size() < 96; ++v) {
                        if (std::find(cs.begin(), cs.end(), v) == cs.end()) {
                            cs.push_back(static_cast<uint16_t>(v));
                        }
                    }
                    tr.forward_backward(w.data(), a.seq, cs, true);
                }
                return true;
            };
            auto measure = [&](const AffinityCandidate& c) -> double {
                tr.set_threads(c.threads, c.cpus);
                tr.zero_grads();
                loader.reset();
                if (!one_step()) return 0.0;  // warmup
                const auto t0 = Clock::now();
                const int reps = 2;
                for (int r = 0; r < reps; ++r) {
                    if (!one_step()) return 0.0;
                }
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                tr.zero_grads();
                return (static_cast<double>(reps) * a.batch * a.seq) / std::max(sec, 1e-9);
            };
            double baseline = 0.0;
            double best = 0.0;
            for (const auto& c : cands) {
                const double tps = measure(c);
                std::printf("affinity-%-14s threads=%d cpus=%s : %.1f tok/s\n",
                            c.name.c_str(), c.threads, fmt_cpus(c.cpus).c_str(), tps);
                std::fflush(stdout);
                if (c.name == "unpinned") baseline = tps;
                if (!have || tps > best) { best = tps; chosen = c; have = true; }
            }
            if (chosen.name != "unpinned" && baseline > 0.0 && best < baseline * 1.05) {
                std::printf("affinity: pinned best %.1f < 5%% over unpinned %.1f; "
                            "keeping unpinned\n", best, baseline);
                chosen = AffinityCandidate{"unpinned", a.threads, {}};
            }
            ::mkdir(a.checkpoint_dir.c_str(), 0755);
            std::ofstream out(affinity_path, std::ios::trunc);
            if (out) out << chosen.name << "\n";
            std::printf("affinity: selected %s\n", chosen.name.c_str());
            std::fflush(stdout);
        }
        tr.set_threads(chosen.threads, chosen.cpus);
    }
    ModelWeights& W = tr.model().weights();

    // Parameter list for AdamW (norms/embeddings get no weight decay).
    std::vector<Param> params;
    auto add = [&](float* p, float* g, size_t n, float wd) {
        params.push_back(Param{p, g, n, std::vector<float>(n, 0.0f), std::vector<float>(n, 0.0f), wd});
    };
    add(W.tok_embeddings.data(), tr.emb_grad().data(), W.tok_embeddings.size(), 0.0f);
    add(W.final_norm.data(), tr.final_norm_grad().data(), W.final_norm.size(), 0.0f);
    for (size_t l = 0; l < W.layers.size(); ++l) {
        auto& lw = W.layers[l];
        auto& g = tr.grads()[l];
        add(lw.attn_norm.data(), g.attn_norm.data(), lw.attn_norm.size(), 0.0f);
        // q_norm / k_norm are fixed gamma=1 buffers: never updated.
        add(lw.wq.data(), g.wq.data(), lw.wq.size(), a.wd);
        if (lw.has_kv) {
            add(lw.wk.data(), g.wk.data(), lw.wk.size(), a.wd);
            add(lw.wv.data(), g.wv.data(), lw.wv.size(), a.wd);
        }
        add(lw.wo.data(), g.wo.data(), lw.wo.size(), a.wd);
        if (lw.has_gla) {
            add(lw.w_alpha.data(), g.w_alpha.data(), lw.w_alpha.size(), a.wd);
            add(lw.w_beta.data(), g.w_beta.data(), lw.w_beta.size(), a.wd);
        }
        add(lw.ffn_norm.data(), g.ffn_norm.data(), lw.ffn_norm.size(), 0.0f);
        add(lw.w_gate.data(), g.w_gate.data(), lw.w_gate.size(), a.wd);
        add(lw.w_up.data(), g.w_up.data(), lw.w_up.size(), a.wd);
        add(lw.w_down.data(), g.w_down.data(), lw.w_down.size(), a.wd);
    }

    // Optional resume of AdamW moments from optimizer-<step>.bin next to it.
    int resume_step = 0;
    if (!a.resume.empty()) {
        std::string opt_path = a.resume;
        const size_t slash = opt_path.find_last_of('/');
        const size_t dot = opt_path.find_last_of('.');
        const std::string name = opt_path.substr(slash + 1, dot - slash - 1);
        const std::string step_str = name.substr(name.find_last_of('-') + 1);
        opt_path = (slash == std::string::npos ? std::string() : opt_path.substr(0, slash + 1))
                   + "optimizer-" + step_str + ".bin";
        std::ifstream in(opt_path, std::ios::binary);
        if (in) {
            uint64_t nparams = 0;
            uint32_t step_u = 0;
            in.read(reinterpret_cast<char*>(&nparams), 8);
            in.read(reinterpret_cast<char*>(&step_u), 4);
            resume_step = static_cast<int>(step_u);
            for (auto& p : params) {
                uint64_t n = 0;
                in.read(reinterpret_cast<char*>(&n), 8);
                if (n != p.n) { std::fprintf(stderr, "train: optimizer state mismatch\n"); return 1; }
                in.read(reinterpret_cast<char*>(p.m.data()), static_cast<std::streamsize>(n * 4));
                in.read(reinterpret_cast<char*>(p.v.data()), static_cast<std::streamsize>(n * 4));
            }
            std::printf("resumed optimizer state from %s at step %d\n", opt_path.c_str(), resume_step);
        }
    }

    std::vector<uint16_t> seq(static_cast<size_t>(a.seq) + 1);
    std::vector<uint16_t> cands;
    std::vector<uint16_t> window(static_cast<size_t>(a.seq));
    long long total_tokens = 0;
    const auto t_start = Clock::now();

    for (int step = 1; step <= a.steps; ++step) {
        const auto ts = Clock::now();
        float loss = 0.0f;
        tr.zero_grads();
        // At the full 4K context the causal window needs only seq tokens
        // (the last position's target wraps to the window start).
        const size_t need = std::min(seq.size(), static_cast<size_t>(h.max_seq_len));
        for (int b = 0; b < a.batch; ++b) {
            size_t got = loader.read(seq.data(), need);
            if (got != need) {
                loader.reset();
                got = loader.read(seq.data(), need);
            }
            if (got != need) {
                std::fprintf(stderr, "train: shard too short\n");
                return 1;
            }
            std::copy(seq.begin(), seq.begin() + a.seq, window.begin());

            // Candidate set: all tokens for parity mode, else targets + fill.
            cands.clear();
            if (a.full_softmax) {
                for (uint32_t v = 0; v < h.vocab_size; ++v) cands.push_back(static_cast<uint16_t>(v));
            } else {
                for (int t = 1; t <= a.seq; ++t) {
                    const uint16_t v = seq[t];
                    if (std::find(cands.begin(), cands.end(), v) == cands.end()) cands.push_back(v);
                }
                for (uint32_t v = 0; v < h.vocab_size && cands.size() < 96; ++v) {
                    if (std::find(cands.begin(), cands.end(), v) == cands.end()) {
                        cands.push_back(static_cast<uint16_t>(v));
                    }
                }
            }
            loss += tr.forward_backward(window.data(), a.seq, cands, true) / a.batch;
        }

        // Global gradient-norm clipping.
        double sq = 0.0;
        for (const auto& p : params) {
            if (!p.g) continue;
            for (size_t i = 0; i < p.n; ++i) sq += static_cast<double>(p.g[i]) * p.g[i];
        }
        const double gnorm = std::sqrt(sq);
        const float clip_scale = (gnorm > a.clip) ? static_cast<float>(a.clip / gnorm) : 1.0f;
        if (clip_scale != 1.0f) {
            for (auto& p : params) {
                if (!p.g) continue;
                for (size_t i = 0; i < p.n; ++i) p.g[i] *= clip_scale;
            }
        }

        // Cosine schedule with linear warmup.
        float lr = a.lr;
        if (step <= a.warmup) {
            lr = a.lr * step / a.warmup;
        } else {
            const float progress = (step - a.warmup) / std::max(1.0f, a.steps - a.warmup);
            lr = a.lr * 0.5f * (1.0f + std::cos(3.14159265f * std::min(progress, 1.0f)));
        }

        for (auto& p : params) {
            if (!p.g) continue;
            adamw_step(p.p, p.m.data(), p.v.data(), p.g, p.n,
                       lr, a.beta1, a.beta2, a.eps, p.wd, resume_step + step);
        }

        const double secs = std::chrono::duration<double>(Clock::now() - ts).count();
        total_tokens += static_cast<long long>(a.batch) * a.seq;
        if (step % a.log_every == 0 || step == a.steps || a.smoke) {
            std::printf("step=%d loss=%.4f tok/s=%.1f ms/step=%.1f\n", step, loss,
                        (a.batch * a.seq) / secs, secs * 1000.0);
            std::fflush(stdout);
        }

        if (a.checkpoint_every > 0 && step % a.checkpoint_every == 0) {
            ::mkdir(a.checkpoint_dir.c_str(), 0755);
            write_model_bin(a.checkpoint_dir + "/checkpoint-" + std::to_string(step) + ".bin",
                            W, h.tie_embeddings != 0);
            std::ofstream of(a.checkpoint_dir + "/optimizer-" + std::to_string(step) + ".bin",
                             std::ios::binary | std::ios::trunc);
            const uint64_t nparams = params.size();
            const uint32_t step_u = static_cast<uint32_t>(step);
            of.write(reinterpret_cast<const char*>(&nparams), 8);
            of.write(reinterpret_cast<const char*>(&step_u), 4);
            for (const auto& p : params) {
                const uint64_t n = p.n;
                of.write(reinterpret_cast<const char*>(&n), 8);
                of.write(reinterpret_cast<const char*>(p.m.data()),
                         static_cast<std::streamsize>(n * 4));
                of.write(reinterpret_cast<const char*>(p.v.data()),
                         static_cast<std::streamsize>(n * 4));
            }
        }
    }
    const double total_s = std::chrono::duration<double>(Clock::now() - t_start).count();
    std::printf("done: %d steps, %lld tokens, %.1f tok/s overall\n",
                a.steps, total_tokens, total_tokens / total_s);
    return 0;
}
