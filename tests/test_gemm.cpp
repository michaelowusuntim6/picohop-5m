#include "gemm.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Shape { int m, n, k; };

std::vector<float> make(const size_t n, uint32_t& seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        v[i] = (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.2f;
    }
    return v;
}

int correctness() {
    const std::vector<Shape> shapes = {
        {1, 128, 128}, {7, 128, 128}, {63, 64, 63}, {64, 64, 64},
        {127, 128, 127}, {128, 128, 128}, {129, 129, 129}, {383, 384, 128},
        {384, 128, 128}, {128, 384, 128}, {4096, 128, 128}, {64, 4096, 128},
        {64, 128, 128}, {64, 384, 128}, {64, 128, 384}, {128, 128, 384},
        {64, 128, 4096}, {4095, 16, 128}, {96, 96, 96}, {192, 192, 192},
    };
    int failures = 0;
    for (const auto& s : shapes) {
        uint32_t seed = 7;
        auto A = make(static_cast<size_t>(s.m) * s.k, seed);
        auto B = make(static_cast<size_t>(s.k) * s.n, seed);
        auto C0 = make(static_cast<size_t>(s.m) * s.n, seed);
        auto ref = C0, got = C0;
        picohop::gemm_naive(ref.data(), A.data(), B.data(), s.m, s.n, s.k, 1.0f);
        picohop::gemm(got.data(), A.data(), B.data(), s.m, s.n, s.k, 1.0f);
        float max_diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        }
        const bool ok = max_diff < 1e-5f;
        std::printf("[%s] %4dx%4dx%4d  max_abs_diff %.3e\n", ok ? "PASS" : "FAIL",
                    s.m, s.n, s.k, max_diff);
        if (!ok) ++failures;
    }
    return failures;
}

void bench_one(const Shape& s) {
    const size_t bytes_a = static_cast<size_t>(s.m) * s.k;
    const size_t bytes_b = static_cast<size_t>(s.k) * s.n;
    const size_t bytes_c = static_cast<size_t>(s.m) * s.n;
    uint32_t seed = 11;
    auto A = make(bytes_a, seed);
    auto B = make(bytes_b, seed);
    auto C = make(bytes_c, seed);

    const int iters = (s.m >= 4096) ? 3 : (s.m >= 2048) ? 5 : (s.m >= 128 ? 50 : 200);
    for (int i = 0; i < 3; ++i) picohop::gemm(C.data(), A.data(), B.data(), s.m, s.n, s.k);
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        picohop::gemm(C.data(), A.data(), B.data(), s.m, s.n, s.k);
    }
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    const double flops = 2.0 * s.m * s.n * s.k * iters;
    std::printf("BENCH %4dx%4dx%4d : %7.3f GFLOP/s  (%.3f s, %d iters)\n",
                s.m, s.n, s.k, flops / sec / 1e9, sec, iters);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        const int threads = argc > 2 ? std::atoi(argv[2]) : 1;
        picohop::ThreadPool* pool = nullptr;
        if (threads > 1) {
            pool = new picohop::ThreadPool(threads);
            picohop::gemm_set_thread_pool(pool);
        }
        std::printf("GEMM bench: %d thread(s)\n", threads);
        bench_one({384, 128, 128});
        bench_one({128, 384, 128});
        bench_one({128, 128, 128});
        bench_one({4096, 128, 128});
        bench_one({8192, 128, 128});
        bench_one({8192, 384, 128});
        bench_one({8192, 128, 384});
        picohop::gemm_set_thread_pool(nullptr);
        delete pool;
        return 0;
    }
    const int failures = correctness();
    std::printf("%s (%d failure(s))\n", failures ? "TESTS FAILED" : "ALL TESTS PASSED",
                failures);
    return failures ? 1 : 0;
}
