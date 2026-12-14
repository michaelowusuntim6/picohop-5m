#include "kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
int failures = 0;

void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

void test_rmsnorm() {
    const int n = 128;
    std::vector<float> x(n), r(n), g(n), a(n), b(n);
    for (int i = 0; i < n; ++i) {
        x[i] = std::sin(i * 0.1f); r[i] = std::cos(i * 0.07f); g[i] = 1.0f + i * 0.001f;
    }
    float inv_a = 0, inv_b = 0;
    picohop::rmsnorm_add(x.data(), r.data(), g.data(), a.data(), &inv_a, n, 1e-6f);
    for (int i = 0; i < n; ++i) b[i] = x[i] + r[i];  // unfused: add, then RMSNorm
    float ss = 0;
    for (int i = 0; i < n; ++i) ss += b[i] * b[i];
    const float inv = 1.0f / std::sqrt(ss / n + 1e-6f);
    for (int i = 0; i < n; ++i) b[i] = b[i] * inv * g[i];
    inv_b = inv;
    std::printf("       rmsnorm max_abs_diff %.3e\n", max_diff(a, b));
    check(max_diff(a, b) < 1e-6f && std::fabs(inv_a - inv_b) < 1e-6f, "fused RMSNorm+residual");
}

void test_swiglu(bool bench) {
    const int n = 384;
    std::vector<float> gate(n), up(n), fused(n), unfused(n), silu(n);
    for (int i = 0; i < n; ++i) {
        gate[i] = std::sin(i * 0.13f); up[i] = std::cos(i * 0.19f);
    }
    picohop::swiglu_act(gate.data(), up.data(), fused.data(), n);
    for (int i = 0; i < n; ++i) silu[i] = gate[i] / (1.0f + std::exp(-gate[i]));
    for (int i = 0; i < n; ++i) unfused[i] = silu[i] * up[i];
    std::printf("       swiglu max_abs_diff %.3e\n", max_diff(fused, unfused));
    check(max_diff(fused, unfused) < 1e-6f, "fused SwiGLU correctness");
    if (!bench) return;
    const int iters = 200000;
    auto t0 = Clock::now();
    for (int k = 0; k < iters; ++k) picohop::swiglu_act(gate.data(), up.data(), fused.data(), n);
    double tf = std::chrono::duration<double>(Clock::now() - t0).count();
    t0 = Clock::now();
    for (int k = 0; k < iters; ++k) {
        for (int i = 0; i < n; ++i) silu[i] = gate[i] / (1.0f + std::exp(-gate[i]));
        for (int i = 0; i < n; ++i) unfused[i] = silu[i] * up[i];
    }
    double tu = std::chrono::duration<double>(Clock::now() - t0).count();
    std::printf("       swiglu fused %.3fs unfused %.3fs = %.2fx\n", tf, tu, tu / tf);
    check(tu / tf >= 1.3, "fused SwiGLU >= 1.3x unfused");
}

void test_softmax_ce() {
    const int n = 4096;
    std::vector<float> logits(n);
    for (int i = 0; i < n; ++i) logits[i] = std::sin(i * 0.01f) * 30.0f;
    const int target = 1234;
    const float fused = picohop::softmax_ce(logits.data(), n, target);
    float mx = logits[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += std::exp(logits[i] - mx);
    const float unfused = -(logits[target] - mx - std::log(sum));
    std::printf("       softmax+CE max_abs_diff %.3e\n", std::fabs(fused - unfused));
    check(std::fabs(fused - unfused) < 1e-3f, "fused softmax+cross-entropy");
}

void test_adamw() {
    const int n = 4096;
    std::vector<float> th(n), m(n), v(n), g(n), a(n), am(n), av(n);
    for (int i = 0; i < n; ++i) {
        th[i] = 0.01f * std::sin(i); m[i] = 0.001f * std::cos(i);
        v[i] = 0.0001f; g[i] = std::sin(i * 0.3f) * 0.01f;
    }
    a = th; am = m; av = v;
    picohop::adamw_step(a.data(), am.data(), av.data(), g.data(), n,
                        3e-4f, 0.9f, 0.95f, 1e-8f, 0.1f, 1);
    const float b1 = 0.9f, b2 = 0.95f, lr = 3e-4f;
    const float bc1 = 1.0f / (1.0f - b1), bc2 = 1.0f / (1.0f - b2);
    for (int i = 0; i < n; ++i) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        th[i] = th[i] * (1 - lr * 0.1f) - lr * (m[i] * bc1) / (std::sqrt(v[i] * bc2) + 1e-8f);
    }
    std::printf("       adamw max_abs_diff %.3e\n", max_diff(a, th));
    check(max_diff(a, th) < 1e-6f, "fused AdamW");
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    test_rmsnorm();
    test_swiglu(bench);
    test_softmax_ce();
    test_adamw();
    std::printf("%s (%d failure(s))\n", failures ? "TESTS FAILED" : "ALL TESTS PASSED", failures);
    return failures ? 1 : 0;
}
