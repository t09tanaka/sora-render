// The only shared header that is allowed to look at the target language. SORA_FAST_MATH is for values
// that feed noise, where the last few bits do not matter; it takes angles in [-pi, pi].
//
// Everything under include/sora/shared is pure by-value arithmetic that compiles unchanged
// as C++20, Metal Shading Language and CUDA. No pointers, no buffers, no textures, no ray
// traversal: those belong to the individual backends.
#ifndef SORA_SHARED_PLATFORM_H
#define SORA_SHARED_PLATFORM_H

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#define SORA_HD inline
#define SORA_CONSTANT constant
#define SORA_MATH(name) metal::name
#define SORA_FAST_MATH(name) metal::fast::name

#elif defined(__NVCC__)

#include <cuda_runtime.h>
#include <bit>
#define SORA_HD __host__ __device__ inline
#define SORA_CONSTANT static constexpr
#define SORA_MATH(name) ::name##f
#define SORA_FAST_MATH(name) SORA_MATH(name)

#elif defined(__CUDACC__) || defined(__CUDA__)

// compile-only checks may run without the CUDA toolkit, hence the compiler builtins.
#define SORA_HD __attribute__((host)) __attribute__((device)) inline
#define SORA_CONSTANT static constexpr
#define SORA_MATH(name) __builtin_##name##f
#define SORA_FAST_MATH(name) SORA_MATH(name)

#else

#include <bit>
#include <cmath>
#define SORA_HD inline
#define SORA_CONSTANT inline constexpr
#define SORA_MATH(name) std::name
#define SORA_FAST_MATH(name) SORA_MATH(name)

#endif

namespace sora {

typedef unsigned int u32;

#if defined(__METAL_VERSION__)
SORA_HD u32 float_bits(float x) { return as_type<u32>(x); }
SORA_HD float bits_float(u32 x) { return as_type<float>(x); }
SORA_HD u32 reverse_bits32(u32 x) { return metal::reverse_bits(x); }
#elif defined(__CUDA_ARCH__) && defined(__NVCC__)
SORA_HD u32 float_bits(float x) { return __float_as_uint(x); }
SORA_HD float bits_float(u32 x) { return __uint_as_float(x); }
SORA_HD u32 reverse_bits32(u32 x) { return __brev(x); }
#elif defined(__clang__) && defined(__CUDA__)
SORA_HD u32 float_bits(float x) { return __builtin_bit_cast(u32, x); }
SORA_HD float bits_float(u32 x) { return __builtin_bit_cast(float, x); }
SORA_HD u32 reverse_bits32(u32 x) { return __builtin_bitreverse32(x); }
#else
SORA_HD u32 float_bits(float x) { return std::bit_cast<u32>(x); }
SORA_HD float bits_float(u32 x) { return std::bit_cast<float>(x); }
#if defined(__clang__)
SORA_HD u32 reverse_bits32(u32 x) { return __builtin_bitreverse32(x); }
#else
SORA_HD u32 reverse_bits32(u32 x) {
    x = (x << 16) | (x >> 16);
    x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4);
    x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2);
    return ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
}
#endif
#endif

SORA_CONSTANT float kPi = 3.14159265358979323846f;
SORA_CONSTANT float kInvPi = 0.31830988618379067154f;

SORA_HD float f_sqrt(float x) { return SORA_MATH(sqrt)(x); }
// These two may be wrong in the last few bits and differ between targets, for much less time.
#if defined(__METAL_VERSION__)
SORA_HD float rough_inverse(float x) { return metal::fast::divide(1.0f, x); }
SORA_HD float rough_inverse_sqrt(float x) { return metal::fast::rsqrt(x); }
#else
SORA_HD float rough_inverse(float x) { return 1.0f / x; }
SORA_HD float rough_inverse_sqrt(float x) { return 1.0f / f_sqrt(x); }
#endif
SORA_HD float rough_sqrt(float x) { return x > 0.0f ? x * rough_inverse_sqrt(x) : 0.0f; }
SORA_HD float f_sin(float x) { return SORA_MATH(sin)(x); }
SORA_HD float f_cos(float x) { return SORA_MATH(cos)(x); }
SORA_HD float f_log(float x) { return SORA_MATH(log)(x); }
SORA_HD float f_log2(float x) { return SORA_MATH(log2)(x); }
SORA_HD float f_exp(float x) { return SORA_MATH(exp)(x); }
SORA_HD float f_pow(float x, float y) { return SORA_MATH(pow)(x, y); }
SORA_HD float f_atan(float x) { return SORA_MATH(atan)(x); }
SORA_HD float f_atan2(float y, float x) { return SORA_MATH(atan2)(y, x); }
SORA_HD float f_acos(float x) { return SORA_MATH(acos)(x); }
SORA_HD float f_tan(float x) { return SORA_MATH(tan)(x); }
SORA_HD float f_floor(float x) { return SORA_MATH(floor)(x); }
SORA_HD float f_abs(float x) { return SORA_MATH(fabs)(x); }
SORA_HD float f_min(float a, float b) { return a < b ? a : b; }
SORA_HD float f_max(float a, float b) { return a > b ? a : b; }
SORA_HD float f_clamp(float x, float lo, float hi) { return f_min(f_max(x, lo), hi); }
SORA_HD float f_lerp(float a, float b, float t) { return a + (b - a) * t; }

// Bit test rather than isnan(): stays correct under fast-math.
SORA_HD bool is_nan_bits(float x) { return (float_bits(x) & 0x7fffffffu) > 0x7f800000u; }
SORA_HD bool is_inf_bits(float x) { return (float_bits(x) & 0x7fffffffu) == 0x7f800000u; }

}  // namespace sora

#endif
