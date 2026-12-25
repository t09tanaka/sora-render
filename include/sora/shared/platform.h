// The only shared header that is allowed to look at the target language.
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

#elif defined(__CUDACC__) || defined(__CUDA__)

// compile-only checks may run without the CUDA toolkit, hence the compiler builtins.
#define SORA_HD __attribute__((host)) __attribute__((device)) inline
#define SORA_CONSTANT static constexpr
#define SORA_MATH(name) __builtin_##name##f

#else

#include <bit>
#include <cmath>
#define SORA_HD inline
#define SORA_CONSTANT inline constexpr
#define SORA_MATH(name) std::name

#endif

namespace sora {

typedef unsigned int u32;

#if defined(__METAL_VERSION__)
SORA_HD u32 float_bits(float x) { return as_type<u32>(x); }
SORA_HD float bits_float(u32 x) { return as_type<float>(x); }
#elif defined(__CUDACC__) || defined(__CUDA__)
SORA_HD u32 float_bits(float x) { return __builtin_bit_cast(u32, x); }
SORA_HD float bits_float(u32 x) { return __builtin_bit_cast(float, x); }
#else
SORA_HD u32 float_bits(float x) { return std::bit_cast<u32>(x); }
SORA_HD float bits_float(u32 x) { return std::bit_cast<float>(x); }
#endif

SORA_CONSTANT float kPi = 3.14159265358979323846f;
SORA_CONSTANT float kInvPi = 0.31830988618379067154f;

SORA_HD float f_sqrt(float x) { return SORA_MATH(sqrt)(x); }
SORA_HD float f_sin(float x) { return SORA_MATH(sin)(x); }
SORA_HD float f_cos(float x) { return SORA_MATH(cos)(x); }
SORA_HD float f_log2(float x) { return SORA_MATH(log2)(x); }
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
