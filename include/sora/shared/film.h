// Film-side colour helpers: LUT lookup, sRGB transfer and emulsion grain. By-value arithmetic
// only, so the same source compiles as C++20, Metal and CUDA.
#ifndef SORA_SHARED_FILM_H
#define SORA_SHARED_FILM_H

#include "sora/shared/rng.h"
#include "sora/shared/vec.h"

namespace sora {

struct LutAxis {
    u32 index;       // lower grid index, at most size - 2
    float fraction;  // position inside the cell, in [0, 1]
};

// Clamps to the domain before scaling. NaN compares false in f_max and so maps to the lower end.
SORA_HD LutAxis lut_axis(float value, float lo, float hi, u32 size) {
    const float clamped = f_clamp(value, lo, hi);
    const float position = (clamped - lo) / (hi - lo) * (float)(size - 1u);
    const float last = (float)(size - 2u);
    LutAxis r;
    if (position >= last) {
        r.index = size - 2u;
        r.fraction = f_min(position - last, 1.0f);
    } else {
        r.index = (u32)position;
        r.fraction = position - (float)r.index;
    }
    return r;
}

// Trilinear blend of the eight corners of one LUT cell. cXYZ: X is the red offset, Y green, Z blue.
SORA_HD Vec3 lut_trilinear(Vec3 c000, Vec3 c100, Vec3 c010, Vec3 c110, Vec3 c001, Vec3 c101, Vec3 c011,
                           Vec3 c111, float fx, float fy, float fz) {
    const Vec3 x00 = lerp(c000, c100, fx);
    const Vec3 x10 = lerp(c010, c110, fx);
    const Vec3 x01 = lerp(c001, c101, fx);
    const Vec3 x11 = lerp(c011, c111, fx);
    return lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz);
}

// IEC 61966-2-1. Inputs are clamped to [0, 1], so NaN becomes 0 and the result is always finite.
SORA_HD float srgb_decode(float v) {
    v = f_clamp(v, 0.0f, 1.0f);
    return v <= 0.04045f ? v * (1.0f / 12.92f) : SORA_FAST_MATH(pow)((v + 0.055f) * (1.0f / 1.055f), 2.4f);
}

SORA_HD float srgb_encode(float v) {
    v = f_clamp(v, 0.0f, 1.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * SORA_FAST_MATH(pow)(v, 1.0f / 2.4f) - 0.055f;
}

// Three independent N(0, 1) values per lattice corner: Box-Muller on the 96 bits of one hash. The third
// value makes do with 16 bits for its radius, which end at 4.7 standard deviations.
SORA_HD Vec3 lattice_normals(u32 ix, u32 iy, u32 frame) {
    const UInt3 h = pcg3d(ix, iy, frame);
    // All arguments of the logarithm lie in (0, 1].
    const float r1 = f_sqrt(-2.0f * SORA_FAST_MATH(log)(1.0f - unit_float(h.x)));
    const float r2 = f_sqrt(-2.0f * SORA_FAST_MATH(log)((float)((h.z >> 16) + 1u) * (1.0f / 65536.0f)));
    const float a1 = 2.0f * kPi * (unit_float(h.y) - 0.5f);
    const float a2 = 2.0f * kPi * ((float)(h.z & 0xffffu) * (1.0f / 65536.0f) - 0.5f);
    return vec3(r1 * SORA_FAST_MATH(cos)(a1), r1 * SORA_FAST_MATH(sin)(a1), r2 * SORA_FAST_MATH(cos)(a2));
}

// Three independent Gaussian fields with zero mean and unit variance at film position (x, y), in grain
// cells. Bilinear weights are divided by the root of their squared sum, so the variance is one
// everywhere; plain interpolation would shrink it to as little as 1/4 at cell centres. `frame` is any
// value.
SORA_HD Vec3 grain_fields(u32 frame, float x, float y) {
    // Clamp before the integer conversion: NaN and huge positions stay defined.
    const float px = f_clamp(x, -1e6f, 1e6f);
    const float py = f_clamp(y, -1e6f, 1e6f);
    const float fx = f_floor(px);
    const float fy = f_floor(py);
    const float tx = px - fx;
    const float ty = py - fy;
    const u32 ix = (u32)(int)fx;
    const u32 iy = (u32)(int)fy;
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    const Vec3 sum = lattice_normals(ix, iy, frame) * w00 + lattice_normals(ix + 1u, iy, frame) * w10 +
                     lattice_normals(ix, iy + 1u, frame) * w01 + lattice_normals(ix + 1u, iy + 1u, frame) * w11;
    // The squared weights sum to at least 1/4, so the divisor is never zero.
    return sum / f_sqrt(w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11);
}

// One channel: `g` is unit variance. The modulation exp(a g - a^2 / 2) has mean one, because
// E[exp(a g)] = exp(a^2 / 2) for a standard normal g, so the mean light is unchanged.
SORA_HD float apply_grain_channel(float display, float strength, float g) {
    const float v = srgb_decode(display);
    // Strongest in the midtones, zero at pure black and white.
    const float a = strength * 2.0f * f_sqrt(v * (1.0f - v));
    return srgb_encode(f_clamp(v * SORA_FAST_MATH(exp)(a * g - 0.5f * a * a), 0.0f, 1.0f));
}

// Applies grain to display-encoded RGB. Any two channels share one of the three fields, so their grain
// is correlated by one half, between that of a colour film and that of a black and white one.
// strength = 0 returns the input unchanged.
SORA_HD Vec3 apply_grain(Vec3 display, float strength, u32 frame, float x, float y) {
    if (strength == 0.0f) return display;
    const Vec3 g = grain_fields(frame, x, y) * 0.70710678118654752f;
    return vec3(apply_grain_channel(display.x, strength, g.x + g.y),
                apply_grain_channel(display.y, strength, g.x + g.z),
                apply_grain_channel(display.z, strength, g.y + g.z));
}

// Grain of pixel (x, y). The size of a cell is tied to the height of the picture, so a film looks the
// same in every resolution; below 1080 lines every pixel gets grain of its own.
SORA_CONSTANT float kGrainCellsPerHeight = 1080.0f;
SORA_HD Vec3 film_grain(Vec3 display, float strength, u32 frame, u32 x, u32 y, u32 height) {
    const float cells = kGrainCellsPerHeight / (float)height;
    return apply_grain(display, strength, frame, ((float)x + 0.5f) * cells, ((float)y + 0.5f) * cells);
}

}  // namespace sora

#endif
