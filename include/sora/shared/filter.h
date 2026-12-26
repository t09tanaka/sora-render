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
SORA_HD Vec3 decode_octahedral(float u, float v) {
    float z = 1.0f - f_abs(u) - f_abs(v);
    float fold = f_max(-z, 0.0f);
    return normalize(vec3(u + (u >= 0.0f ? -fold : fold), v + (v >= 0.0f ? -fold : fold), z));
}
SORA_HD Vec3 unpack_normal(u32 bits) {
    return decode_octahedral(unpack_snorm16(bits & 0xffffu), unpack_snorm16(bits >> 16));
}

// A packed normal cut down to 11 bits per axis, with 10 bits that tell surfaces apart: `side` is one bit,
// and two different instances only look the same if their numbers differ by a multiple of 512.
SORA_HD u32 pack_surface(u32 normal, u32 instance, u32 side) {
    u32 u = (u32)(unpack_snorm16(normal & 0xffffu) * 1023.0f + 1023.5f);
    u32 v = (u32)(unpack_snorm16(normal >> 16) * 1023.0f + 1023.5f);
    return u | (v << 11) | ((instance & 0x1ffu) << 23) | (side << 22);
}
SORA_HD Vec3 surface_normal(u32 bits) {
    return decode_octahedral((float)(bits & 0x7ffu) * (1.0f / 1023.0f) - 1.0f,
                             (float)((bits >> 11) & 0x7ffu) * (1.0f / 1023.0f) - 1.0f);
}
SORA_HD bool same_instance(u32 a, u32 b) { return ((a ^ b) >> 22) == 0u; }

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

// A curved mirror bends the plane of incidence and the direction across it differently, as Coddington's
// equations describe. These are the two factors between a tilt of the light and the way that a reflection
// moves on the surface, which has the curvature 1 / radius, positive if it is convex.
struct MirrorBend {
    float across, along;
};
SORA_HD MirrorBend mirror_bend(float view, float object_distance, float curvature, float cos_view) {
    float flat = 1.0f / view + 1.0f / f_max(object_distance, 1e-4f * view);
    float bend = 2.0f * curvature * cos_view;
    MirrorBend r;  // a concave mirror may have the image in the eye, where nothing can be said of its motion
    r.across = f_max(flat + bend, 1e-3f * flat);
    r.along = f_max(flat * cos_view * cos_view + bend, 1e-3f * flat);
    return r;
}
// Where the reflection seen in a surface point moves on the surface when the eye moves by `shift`, to first
// order. `to_eye` is a unit vector.
SORA_HD Vec3 reflection_shift(Vec3 normal, Vec3 to_eye, float view, MirrorBend bend, Vec3 shift) {
    Vec3 seen = (shift - to_eye * dot(shift, to_eye)) / view;
    seen = seen - normal * dot(seen, normal);
    Vec3 plane = to_eye - normal * dot(to_eye, normal);  // direction of the plane of incidence
    float length2 = dot(plane, plane);
    Vec3 along = length2 > 1e-8f ? plane * (dot(seen, plane) / length2) : vec3(0.0f);
    return (seen - along) / bend.across + along / bend.along;
}

// Does a reflection show the same thing as before, judged by the nearness() of what it shows? From one for
// yes to zero for no.
SORA_HD float same_distance(float now, float before) {
    return f_clamp(1.0f - (f_abs(before - now) - 0.03f) * 10.0f, 0.0f, 1.0f);
}

// Each pixel of the filter holds the mean of its two chains and half the difference between them, the
// latter as one number for all three colours. This is the squared distance between two pixels in the chain
// that brings them closer together: `mean` apart in the means, `split` in the half differences.
SORA_HD float chain_distance2(Vec3 mean, float split) {
    float d2 = dot(mean, mean) - 2.0f * f_abs(split * (mean.x + mean.y + mean.z)) + 3.0f * split * split;
    return f_max(d2, 0.0f);
}

// The wavelet filter has four passes, whose pixels are 1, 2, 4 and 8 apart. The first two average 3 x 3 pixels with
// weights of 1/4, 1/8 and 1/16, the wide ones only the pixel, 1/4, and the four across its corners, 3/16 each. Those
// lie between the pixels that the pass before has averaged, so that this leaves no more noise than all nine would, and
// distant pixels are what costs time.
//
// Were the noise of its input independent, a pass would reduce the variance to the sum of w^2 v. It is not after the
// first pass: neighbours have averaged some of the same pixels. What this adds, as a share of the variance that
// pixels with full correlation would keep, follows from the filter alone where all weights are open; the
// true variance there is 1.4938, 1.0954 and 1.3319 times the sum of w^2 v in passes two to four.
SORA_HD bool pass_is_wide(u32 pass) { return pass >= 2u; }
SORA_HD float pass_correlation(u32 pass) {
    float excess = pass == 0u ? 0.0f : pass == 1u ? 0.4938f : pass == 2u ? 0.0954f : 0.3319f;
    return excess * (pass_is_wide(pass) ? 13.0f / 51.0f : 9.0f / 55.0f);
}
// Variance of a weighted mean: `total` is the sum of the weights w, `squares` that of w^2, and `sum_wv` and
// `sum_w2v` are those of w v and w^2 v, v being the variances of the pixels.
SORA_HD float variance_of_mean(float total, float squares, float sum_wv, float sum_w2v, float correlation) {
    return (sum_w2v + correlation * sum_wv * (total - squares / total)) / (total * total);
}

// The three smallest of a stream of values.
struct Smallest3 {
    float first, second, third;
};
SORA_HD Smallest3 no_values() {
    Smallest3 s;
    s.first = s.second = s.third = 1e30f;
    return s;
}
SORA_HD Smallest3 add_value(Smallest3 s, float x) {
    Smallest3 r;
    r.first = f_min(s.first, x);
    r.second = f_min(s.second, f_max(s.first, x));
    r.third = f_min(s.third, f_max(s.second, x));
    return r;
}

// Samples per chain that the history of a reflection may stand for. A sharp one moves in ways that motion
// vectors only approximate; a blurred one hides that, and needs the samples more.
SORA_HD float specular_memory(float roughness) {
    return f_lerp(3.0f, 10.0f, f_clamp((roughness - 0.1f) * 2.5f, 0.0f, 1.0f));
}

// How many samples of history leave the least error where the light changes by `slope` in every frame, relative
// to itself. A memory of m frames lags behind by m of them, and has 1 / (1 + m) of the variance of the new
// samples after the spatial filter has averaged `filtered` pixels. The sum of the squared errors is least where
// m (1 + m)^2 = k. This solution is off by less than a sixth, which hardly matters so close to a minimum.
SORA_HD float memory_of_change(float slope, float variance, float filtered, float new_samples) {
    float k = f_min(variance / f_max(2.0f * filtered * slope * slope, 1e-20f), 1e12f);
    return new_samples * k / (1.0f + f_pow(k, 2.0f / 3.0f));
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
