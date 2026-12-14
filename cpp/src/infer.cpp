// CLI: load model.bin + vocab.trie, run generation and print tok/s + KV bytes.
#include "model.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

uint16_t sample(const float* logits, uint32_t n, float temp, float top_p,
                std::mt19937& rng) {
    if (temp <= 0.0f) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        return static_cast<uint16_t>(best);
    }
    float mx = logits[0];
    for (uint32_t i = 1; i < n; ++i) mx = std::max(mx, logits[i]);

    std::vector<float> p(n);
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        p[i] = std::exp((logits[i] - mx) / temp);
        sum += p[i];
    }
    for (uint32_t i = 0; i < n; ++i) p[i] /= sum;

    std::vector<uint32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0u);
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return p[a] > p[b]; });

    if (top_p < 1.0f) {
        float cum = 0.0f;
        uint32_t keep = n;
        for (uint32_t k = 0; k < n; ++k) {
            cum += p[idx[k]];
            if (cum > top_p) { keep = k + 1; break; }
        }
        float rescale = 0.0f;
        for (uint32_t k = 0; k < keep; ++k) rescale += p[idx[k]];
        for (uint32_t k = 0; k < keep; ++k) p[idx[k]] /= rescale;
        idx.resize(keep);
    }

    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng), acc = 0.0f;
    for (uint32_t i : idx) {
        acc += p[i];
        if (r <= acc) return static_cast<uint16_t>(i);
    }
    return static_cast<uint16_t>(idx.back());
}

void usage() {
    std::fprintf(stderr,
        "Usage: infer <model.bin> <vocab.trie|-> [prompt] "
        "[--model PATH] [--vocab PATH] [--tokens|--max-new-tokens N] "
        "[--temp T] [--top-p P] [--ids CSV] [--logits PATH] "
        "[--prompt-repeat N] [--measure]\n");
}

}  // namespace

int main(int argc, char** argv) {
    using namespace picohop;
    std::string model_path, trie_path, prompt, ids_str, logits_path;
    int threads = 4;
    int n_gen = 64;
    int prompt_repeat = 0;
    bool measure = false;
    float temp = 0.8f;
    float top_p = 0.9f;
    int positional = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            return (i + 1 < argc) ? argv[++i] : std::string();
        };
        if (a == "--model") {
            model_path = value();
        } else if (a == "--vocab") {
            trie_path = value();
        } else if (a == "--tokens" || a == "--max-new-tokens") {
            n_gen = std::atoi(value().c_str());
        } else if (a == "--temp") {
            temp = static_cast<float>(std::atof(value().c_str()));
        } else if (a == "--top-p") {
            top_p = static_cast<float>(std::atof(value().c_str()));
        } else if (a == "--ids") {
            ids_str = value();
        } else if (a == "--logits") {
            logits_path = value();
        } else if (a == "--prompt-repeat") {
            prompt_repeat = std::atoi(value().c_str());
        } else if (a == "--measure") {
            measure = true;
        } else if (a == "--threads" && i + 1 < argc) {
            threads = std::atoi(value().c_str());
        } else if (!a.empty() && (a[0] != '-' || a == "-")) {
            if (positional == 0 && model_path.empty()) model_path = a;
            else if (positional == 1 && trie_path.empty()) trie_path = a;
            else if (prompt.empty()) prompt = a;
            ++positional;
        }
    }
    if (model_path.empty() || trie_path.empty()) { usage(); return 1; }

    Model model;
    if (!model.load(model_path)) {
        std::fprintf(stderr, "infer: failed to load model %s\n", model_path.c_str());
        return 1;
    }
    model.set_threads(threads);
    const ModelHeader& h = model.header();
    TrieVocab vocab;
    const bool have_vocab = trie_path != "-";
    if (have_vocab) {
        if (!vocab.load(trie_path)) {
            std::fprintf(stderr, "infer: failed to load trie %s\n", trie_path.c_str());
            return 1;
        }
        if (h.vocab_size != vocab.vocab_size()) {
            std::fprintf(stderr, "infer: vocab mismatch (%u vs %u)\n",
                         h.vocab_size, vocab.vocab_size());
            return 1;
        }
    }

    std::vector<uint16_t> prompt_tokens;
    if (!ids_str.empty()) {
        std::stringstream ss(ids_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const long v = std::strtol(item.c_str(), nullptr, 10);
            if (v >= 0 && v < h.vocab_size) prompt_tokens.push_back(static_cast<uint16_t>(v));
        }
    } else if (have_vocab) {
        vocab.encode(prompt, prompt_tokens);
    }
    if (prompt_repeat > 0) {
        prompt_tokens.clear();
        for (int i = 0; i < prompt_repeat && i < static_cast<int>(h.max_seq_len); ++i) {
            prompt_tokens.push_back(static_cast<uint16_t>(i % h.vocab_size));
        }
    }
    if (prompt_tokens.empty()) prompt_tokens.push_back(0);  // <|pad|> as a start token

    std::vector<float> logits(h.vocab_size, 0.0f);
    const auto t0 = Clock::now();
    if (!model.forward_prefill(prompt_tokens.data(), prompt_tokens.size(), logits.data())) return 1;
    const double prefill_s = std::chrono::duration<double>(Clock::now() - t0).count();

    if (!logits_path.empty()) {
        std::FILE* f = std::fopen(logits_path.c_str(), "wb");
        if (!f) return 1;
        std::fwrite(logits.data(), sizeof(float), h.vocab_size, f);
        std::fclose(f);
        std::printf("logits: wrote %u float32 values to %s\n", h.vocab_size, logits_path.c_str());
        return 0;
    }

    std::mt19937 rng(42);
    std::vector<uint16_t> generated;
    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    const auto d0 = Clock::now();
    for (int i = 0; i < n_gen && pos < h.max_seq_len; ++i) {
        const uint16_t next = sample(logits.data(), h.vocab_size, temp, top_p, rng);
        generated.push_back(next);
        if (!model.step(next, pos, logits.data())) return 1;
        ++pos;
    }
    const double decode_s = std::chrono::duration<double>(Clock::now() - d0).count();

    std::string text;
    if (have_vocab) vocab.decode(generated.data(), generated.size(), text);
    std::printf("PicoHop-5M inference (%u layers, d_model=%u)\n", h.n_layers, h.d_model);
    std::printf("prefill: %zu tokens in %.3f s = %.2f tok/s\n",
                prompt_tokens.size(), prefill_s,
                prompt_tokens.size() / std::max(prefill_s, 1e-9));
    std::printf("decode : %zu tokens in %.3f s = %.2f tok/s\n",
                generated.size(), decode_s,
                generated.size() / std::max(decode_s, 1e-9));
    std::printf("KV cache: %zu bytes total (%zu global FP8 Source + %zu local FP16 SWA; "
                "Reader global = %zu bytes)\n",
                model.kv().total_bytes(), model.kv().global_bytes(),
                model.kv().local_bytes(), model.kv().reader_global_bytes());
    std::printf("flags: use_csa2=%u use_fp8_kv=%u\n", h.use_csa2, h.use_fp8_kv);
    std::printf("output: %s\n", text.c_str());
#ifdef PROFILE
    dump_model_profile();
#endif
    if (measure) {
        std::printf("measure_prefill_tokens=%zu\n", prompt_tokens.size());
        std::printf("measure_prefill_seconds=%.4f\n", prefill_s);
        std::printf("measure_prefill_tok_per_s=%.2f\n",
                    prompt_tokens.size() / std::max(prefill_s, 1e-9));
        std::printf("measure_decode_tokens=%zu\n", generated.size());
        std::printf("measure_decode_seconds=%.4f\n", decode_s);
        std::printf("measure_decode_tok_per_s=%.2f\n",
                    generated.size() / std::max(decode_s, 1e-9));
    }
    return 0;
}
