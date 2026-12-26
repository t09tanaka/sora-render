// Arithmetic of the spatiotemporal denoiser: which pixels show the same surface, and how much a
// neighbour counts. No knowledge of buffers; the kernels are in src/hal/metal/fast_filter.metal.
#ifndef SORA_SHARED_FILTER_H
#define SORA_SHARED_FILTER_H

#include "sora/shared/vec.h"

namespace sora {

// Octahedral unit vector, two signed 16-bit values. The error is below 1e-4 radians.
SORA_HD u32 pack_snorm16(float x) {
    float scaled = f_clamp(x, -1.0f, 1.0f) * 32767.0f;
    return (u32)(int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f)) & 0xffffu;
}
SORA_HD float unpack_snorm16(u32 bits) { return (float)((int)(bits << 16) >> 16) * (1.0f / 32767.0f); }

SORA_HD u32 pack_normal(Vec3 n) {
    float s = 1.0f / (f_abs(n.x) + f_abs(n.y) + f_abs(n.z));
    float u = n.x * s, v = n.y * s;
    if (n.z < 0.0f) {
        float folded = (1.0f - f_abs(v)) * (u >= 0.0f ? 1.0f : -1.0f);
        v = (1.0f - f_abs(u)) * (v >= 0.0f ? 1.0f : -1.0f);
        u = folded;
    }
    return pack_snorm16(u) | (pack_snorm16(v) << 16);
}
SORA_HD Vec3 unpack_normal(u32 bits) {
    float u = unpack_snorm16(bits & 0xffffu), v = unpack_snorm16(bits >> 16);
    float z = 1.0f - f_abs(u) - f_abs(v);
    float fold = f_max(-z, 0.0f);
    return normalize(vec3(u + (u >= 0.0f ? -fold : fold), v + (v >= 0.0f ? -fold : fold), z));
}

// Two unorm16 values.
SORA_HD u32 pack_unorm16x2(float x, float y) {
    return (u32)(f_clamp(x, 0.0f, 1.0f) * 65535.0f + 0.5f) | ((u32)(f_clamp(y, 0.0f, 1.0f) * 65535.0f + 0.5f) << 16);
}
SORA_HD float unpack_unorm16(u32 bits) { return (float)(bits & 0xffffu) * (1.0f / 65535.0f); }

// Does `q` lie on the surface through `p`? Distances are measured to the tangent plane, not between
// depths, so surfaces seen at a grazing angle do not fail. `scale` is the distance from the camera.
SORA_HD bool on_same_plane(Vec3 p, Vec3 normal, Vec3 q, float scale, float tolerance) {
    return f_abs(dot(normal, q - p)) <= tolerance * scale;
}

// How close a reflected object looks from a viewer at distance `view`: one on the mirror itself, zero
// at infinity. Its image moves on screen in proportion, so this is the quantity to average.
SORA_HD float nearness(float view, float object_distance) { return view / (view + object_distance); }
SORA_HD float distance_from_nearness(float view, float near) { return view * (1.0f / f_max(near, 1e-4f) - 1.0f); }

// Distance behind a mirror at which the image of a point appears. `curvature` is 1 / radius,
// positive for convex mirrors, whose images are closer. Infinite for a concave mirror in focus.
SORA_HD float mirror_image_distance(float object_distance, float curvature, float cos_view) {
    float d = 1.0f + 2.0f * curvature * object_distance / f_max(cos_view, 0.05f);
    return d > 1e-3f ? object_distance / d : object_distance * 1e3f;
}

// Edge-stopping weight between two colours that differ by `difference`, when noise alone makes the
// squared distance between a colour and its true value `variance`.
SORA_HD float color_weight(Vec3 difference, float variance, float sigma) {
    return f_exp(-f_sqrt(dot(difference, difference)) / (sigma * f_sqrt(variance) + 1e-6f));
}

// How many samples of history are still worth keeping where the light may have changed. `difference` is
// the mean of (new - old) over a region of `count` pixels and `variance` the mean noise of one pixel's
// difference, both relative to the old light. What exceeds the region's noise by `deviations` standard
// deviations, and the small errors of reprojection, is taken for a real change. The old light then
// counts for as many samples as would be equally far off by noise alone, after the spatial filter has
// averaged `filtered` pixels.
SORA_HD float history_limit(float difference, float variance, float count, float deviations, float filtered,
                            float new_samples) {
    const float tolerance = 0.03f;
    float change2 = difference * difference - deviations * deviations * variance / count - tolerance * tolerance;
    return change2 > 0.0f ? new_samples * variance / (filtered * change2) : 1e9f;
}

}  // namespace sora

#endif
