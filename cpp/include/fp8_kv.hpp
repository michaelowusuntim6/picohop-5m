#pragma once

#include <cstddef>
#include <cstdint>

namespace picohop {

// One FP8 vector on disk: 32 E4M3 codes (1 byte each) + one FP32 scale.
constexpr size_t FP8_VEC_BYTES = 36;
constexpr size_t FP8_MAX_CODE_BYTES = 32;  // head_dim of PicoHop-5M

// Encode n floats (n <= 32) into a 36-byte block: codes then FP32 scale.
// Scale = max(amax / 448, 1e-12); all-zero rows use scale = 1.0 exactly.
void fp8_quantize(const float* x, size_t n, uint8_t* dst);

// Reconstruct n floats from a 36-byte block.
void fp8_dequantize(const uint8_t* src, size_t n, float* out);

// E4M3 (FN, max finite 448) scalar conversions.
uint8_t float_to_e4m3(float f);
float e4m3_to_float(uint8_t code);

// FP16 helpers used by the local SWA slots.
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

}  // namespace picohop
