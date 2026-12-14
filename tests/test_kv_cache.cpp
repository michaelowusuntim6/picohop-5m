#include "fp8_kv.hpp"
#include "kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

void check_eq(size_t got, size_t want, const char* name) {
    if (got != want) std::printf("       got %zu, want %zu\n", got, want);
    check(got == want, name);
}

}  // namespace

int main() {
    using namespace picohop;

    HybridKVCache::Config cfg;
    HybridKVCache kv(cfg);

    // ---- Exact byte budget (docs/ARCHITECTURE.md 4.3) -------------------
    check_eq(kv.global_bytes(), 2'654'208, "6 FP8 global slots = 2,654,208 bytes");
    check_eq(kv.local_bytes(), 589'824, "6 FP16 local SWA slots = 589,824 bytes");
    check_eq(kv.total_bytes(), 3'244'032, "total KV = 3,244,032 bytes");
    check_eq(kv.reader_global_bytes(), 0, "Reader global KV allocation = 0 bytes");

    // Flag routing: disabling FP8 for global slots yields the FP16 baseline.
    HybridKVCache::Config fp16_cfg;
    fp16_cfg.use_fp8_kv = false;
    HybridKVCache kv_fp16(fp16_cfg);
    check_eq(kv_fp16.global_bytes(), 4'718'592, "use_fp8_kv=0 -> 4,718,592 global bytes");
    check_eq(kv_fp16.local_bytes(), 589'824, "local SWA unaffected by FP8 flag");

    // ---- CSA2 slot routing ---------------------------------------------
    const uint32_t sources[6] = {2, 6, 10, 14, 18, 22};
    const uint32_t readers[6] = {3, 7, 11, 15, 19, 23};
    for (uint32_t s = 0; s < 6; ++s) {
        if (kv.global_slot_for_layer(sources[s]) != s ||
            kv.global_slot_for_layer(readers[s]) != s) {
            check(false, "CSA2 Source/Reader slot routing");
            break;
        }
    }
    check(true, "CSA2 Source/Reader slot routing");

    // ---- Source and Reader read distinct K, but share V ----------------
    std::vector<float> ks(32), kr(32), v(32), out(32);
    for (uint32_t s = 0; s < 6; ++s) {
        for (uint32_t i = 0; i < 32; ++i) {
            ks[i] = 8.0f + static_cast<float>(i) * 0.125f;
            kr[i] = -16.0f - static_cast<float>(i) * 0.25f;
            v[i] = 0.5f + static_cast<float>(i) * 0.03125f;
        }
        kv.write_global(17, s, ks.data(), kr.data(), v.data());
        // FP8 has 3 mantissa bits (~6% worst-case per element); compare the
        // worst absolute error against each vector's full scale instead.
        auto rel_err = [&](const float* want) {
            float amax = 0.0f, err = 0.0f;
            for (uint32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(want[i]));
            for (uint32_t i = 0; i < 32; ++i) err = std::max(err, std::fabs(out[i] - want[i]));
            return err / amax;
        };
        kv.read_global(17, s, HybridKVCache::K_SOURCE, out.data());
        const float e0 = rel_err(ks.data());
        kv.read_global(17, s, HybridKVCache::K_READER, out.data());
        const float e1 = rel_err(kr.data());
        kv.read_global(17, s, HybridKVCache::VALUE, out.data());
        const float e2 = rel_err(v.data());
        // 3-bit mantissa gives up to ~4% error when amax is small; here we
        // only need to confirm the three streams are distinct and readable.
        if (e0 > 0.08f || e1 > 0.08f || e2 > 0.08f) {
            std::printf("       slot %u rel errors: %g %g %g\n", s, e0, e1, e2);
            check(false, "Source/Reader distinct K and shared V round-trip");
            break;
        }
    }
    check(true, "Source/Reader distinct K and shared V round-trip");

    // ---- FP8 E4M3 round-trip error (normalized by amax) < 0.01 ---------
    std::vector<float> x(32);
    float amax = 0.0f;
    for (uint32_t i = 0; i < 32; ++i) {
        x[i] = (i == 0) ? 10.0f : std::sin(static_cast<float>(i) * 0.7f);
        amax = std::max(amax, std::fabs(x[i]));
    }
    uint8_t codes[FP8_VEC_BYTES];
    std::vector<float> xr(32);
    fp8_quantize(x.data(), 32, codes);
    fp8_dequantize(codes, 32, xr.data());
    float max_err = 0.0f;
    for (uint32_t i = 0; i < 32; ++i) max_err = std::max(max_err, std::fabs(xr[i] - x[i]));
    const float rel = max_err / amax;
    std::printf("       FP8 max abs error %g, amax %g, normalized %g\n", max_err, amax, rel);
    check(rel < 0.01f, "FP8 round-trip normalized error < 0.01");
    check(e4m3_to_float(0x7e) == 448.0f, "E4M3 max finite code = 448");

    // ---- Local SWA ring wrap at token 513 ------------------------------
    for (uint32_t t = 0; t <= 512; ++t) {
        for (uint32_t i = 0; i < 32; ++i) {
            ks[i] = static_cast<float>(t) + static_cast<float>(i) * 0.01f;
            kr[i] = -static_cast<float>(t) + static_cast<float>(i) * 0.02f;
            v[i] = static_cast<float>(t) * 0.5f + static_cast<float>(i) * 0.03f;
        }
        kv.write_local(t, 0, ks.data(), kr.data(), v.data());
    }
    check(!kv.local_in_window(0, 512), "token 0 evicted from 512-token SWA window");
    check(kv.local_in_window(1, 512), "token 1 still in SWA window");
    check(kv.local_in_window(512, 512), "current token in SWA window");

    // Ring slot index 0 was overwritten by t=512; slot 1 still holds t=1.
    kv.read_local(0, 0, HybridKVCache::VALUE, out.data());
    check(std::fabs(out[0] - 512.0f * 0.5f) < 1e-3f, "SWA ring wrapped at token 512");
    kv.read_local(1, 0, HybridKVCache::VALUE, out.data());
    check(std::fabs(out[0] - 1.0f * 0.5f) < 1e-3f, "SWA old ring entry preserved");

    std::printf("\nKV bytes: %zu total (%zu global FP8 + %zu local FP16), "
                "reader global = %zu\n",
                kv.total_bytes(), kv.global_bytes(), kv.local_bytes(), kv.reader_global_bytes());
    std::printf("%s (%d failure(s))\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED",
                failures);
    return failures == 0 ? 0 : 1;
}
