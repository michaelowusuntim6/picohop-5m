#include "fp8_kv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace picohop {
namespace {

// 256-entry decode LUT: e4m3fn layout (sign, 4-bit exp, 3-bit mantissa).
// e = 0: subnormal m * 2^-9; otherwise (1 + m/8) * 2^(e-7).
// e = 15, m = 7 is NaN and decodes as 0 to keep the table finite.
float build_e4m3_entry(uint8_t code) {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t e = (code >> 3) & 0xFu;
    const uint32_t m = code & 7u;
    if (e == 15 && m == 7) return 0.0f;
    double v;
    if (e == 0) {
        v = static_cast<double>(m) * std::ldexp(1.0, -9);
    } else {
        v = (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, static_cast<int>(e) - 7);
    }
    return static_cast<float>(sign ? -v : v);
}

inline uint32_t round_nearest_even(double x) {
    return static_cast<uint32_t>(std::nearbyint(x));
}

}  // namespace

float e4m3_to_float(uint8_t code) {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> table{};
        for (uint32_t i = 0; i < 256; ++i) {
            table[i] = build_e4m3_entry(static_cast<uint8_t>(i));
        }
        return table;
    }();
    return lut[code & 0xffu];
}

uint8_t float_to_e4m3(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 31) & 1u;
    const uint8_t s = static_cast<uint8_t>(sign << 7);
    const uint32_t abs_bits = bits & 0x7fffffffu;

    if (abs_bits >= 0x7f800000u) return static_cast<uint8_t>(s | 0x7f);  // inf/NaN -> NaN code
    if (abs_bits == 0) return s;

    const double v = std::fabs(static_cast<double>(f));
    int exp2 = 0;
    const double frac = std::frexp(v, &exp2);  // v = frac * 2^exp2, frac in [0.5, 1)
    int unbiased = exp2 - 1;
    const double mant_real = frac * 2.0;  // [1, 2)

    uint32_t m = round_nearest_even((mant_real - 1.0) * 8.0);
    if (m >= 8) { m = 0; ++unbiased; }

    if (unbiased > 8) return static_cast<uint8_t>(s | 0x7e);  // saturate at 448
    if (unbiased == 8 && m > 6) m = 6;  // m == 7 is the NaN code

    if (unbiased >= -6) {
        const uint32_t ef = static_cast<uint32_t>(unbiased + 7);
        return static_cast<uint8_t>(s | (ef << 3) | m);
    }

    // Subnormal E4M3: values are m * 2^-9, m in 0..7.
    uint32_t sm = round_nearest_even(std::ldexp(v, 9));
    if (sm >= 8) return static_cast<uint8_t>(s | (1u << 3));  // round up to min normal
    return static_cast<uint8_t>(s | sm);
}

void fp8_quantize(const float* x, size_t n, uint8_t* dst) {
    float amax = 0.0f;
    for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    float scale = 1.0f;
    if (amax > 0.0f) scale = std::max(amax / 448.0f, 1e-12f);

    for (size_t i = 0; i < n; ++i) {
        dst[i] = float_to_e4m3(x[i] / scale);
    }
    for (size_t i = n; i < FP8_MAX_CODE_BYTES; ++i) dst[i] = 0;
    std::memcpy(dst + FP8_MAX_CODE_BYTES, &scale, 4);
}

void fp8_dequantize(const uint8_t* src, size_t n, float* out) {
    float scale;
    std::memcpy(&scale, src + FP8_MAX_CODE_BYTES, 4);
    for (size_t i = 0; i < n; ++i) out[i] = e4m3_to_float(src[i]) * scale;
}

uint16_t float_to_half(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;  // 0x8000 when negative
    const uint32_t exp = (u >> 23) & 0xffu;
    uint32_t mant = u & 0x7fffffu;

    if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));

    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);

    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t hmant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }

    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x400u) { hmant = 0; ++e; if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u); }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | hmant);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 113;  // 127 - 15 + 1
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            bits = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace picohop
