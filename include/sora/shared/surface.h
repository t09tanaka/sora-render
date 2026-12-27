// What a surface may be beyond an opaque BRDF: texture lookups, holes and smooth glass. Definition:
// docs/RENDERING_CONTRACT.md sections 2 and 3. Fetching texels is up to the backends.
#ifndef SORA_SHARED_SURFACE_H
#define SORA_SHARED_SURFACE_H

#include "sora/shared/brdf.h"

namespace sora {

// --- Textures --------------------------------------------------------------------------------

// Linear, not premultiplied.
struct Texel {
    Vec3 color;
    float alpha;
};
static_assert(sizeof(Texel) == 16, "Texel layout");

// The four texels around a point, by their index in the image, and where the point is between them.
struct BilinearTap {
    u32 i00, i10, i01, i11;
    u32 left, right, top, bottom;  // the same as columns and rows
    float fx, fy;
};

SORA_HD float fraction(float x) {
    float f = x - f_floor(x);
    return f >= 0.0f && f <= 1.0f ? f : 0.0f;  // also for coordinates that are not finite
}

// (0, 0) is the lower left corner of the image and (1, 1) the upper right one; row 0 is at the top. Repeats
// in both directions, or only horizontally with `clamp_rows`.
SORA_HD BilinearTap bilinear_tap(Vec2 uv, u32 width, u32 height, bool clamp_rows) {
    float x = fraction(uv.x) * (float)width - 0.5f;
    float y = (clamp_rows ? 1.0f - f_clamp(uv.y, 0.0f, 1.0f) : fraction(1.0f - uv.y)) * (float)height - 0.5f;
    float x0 = f_floor(x), y0 = f_floor(y);
    u32 left = x0 < 0.0f ? width - 1u : (u32)x0;
    u32 right = left + 1u < width ? left + 1u : 0u;
    u32 top = y0 < 0.0f ? (clamp_rows ? 0u : height - 1u) : (u32)y0;
    u32 bottom = y0 < 0.0f ? 0u : (top + 1u < height ? top + 1u : (clamp_rows ? top : 0u));
    BilinearTap t;
    t.i00 = top * width + left;
    t.i10 = top * width + right;
    t.i01 = bottom * width + left;
    t.i11 = bottom * width + right;
    t.left = left;
    t.right = right;
    t.top = top;
    t.bottom = bottom;
    t.fx = x - x0;
    t.fy = y - y0;
    return t;
}

SORA_HD Texel mix_texels(BilinearTap t, Texel t00, Texel t10, Texel t01, Texel t11) {
    Texel r;
    r.color = lerp(lerp(t00.color, t10.color, t.fx), lerp(t01.color, t11.color, t.fx), t.fy);
    r.alpha = f_lerp(f_lerp(t00.alpha, t10.alpha, t.fx), f_lerp(t01.alpha, t11.alpha, t.fx), t.fy);
    return r;
}

// Equirectangular map: +y is the upper edge and -z the centre, with +x to the right of it.
// Near the poles the cosine d.y rounds to one long before the angle is zero, so both components decide about it.
SORA_HD Vec2 equirect_uv(Vec3 d) {
    float theta = f_atan2(f_sqrt(d.x * d.x + d.z * d.z), d.y);
    return vec2(0.5f + 0.5f * kInvPi * f_atan2(d.x, -d.z), 1.0f - kInvPi * theta);
}
SORA_HD Vec3 equirect_direction(Vec2 uv) {
    float phi = 2.0f * kPi * (uv.x - 0.5f), theta = kPi * (1.0f - uv.y);
    return vec3(f_sin(theta) * f_sin(phi), f_cos(theta), -f_sin(theta) * f_cos(phi));
}

// --- Holes -----------------------------------------------------------------------------------

// Part of the surface that is there, given the alpha of base_color_tex.
SORA_HD float coverage(Material m, float alpha) {
    float a = m.opacity * alpha;
    return m.alpha_cutoff > 0.0f ? (a < m.alpha_cutoff ? 0.0f : 1.0f) : a;
}
// Uniform that decides if a ray meets a surface or passes: it does the latter when this is not below coverage().
// `segment` numbers the rays of a path. Depends on nothing else, so the order in which surfaces are found does not
// matter.
SORA_HD float hole_random(u32 seed, u32 pixel, u32 sample_index, u32 segment, u32 instance, u32 primitive) {
    UInt3 h = pcg3d(pixel, sample_index, seed ^ 0x2545f491u);
    return unit_float(pcg3d(h.x ^ instance, h.y ^ primitive, h.z ^ segment).x);
}
// Every bounce has the path's own ray, the one to its light and up to six from the fog to lights.
SORA_HD u32 path_segment(u32 depth) { return depth * 8u; }
SORA_HD u32 light_segment(u32 depth) { return depth * 8u + 1u; }
SORA_HD u32 fog_segment(u32 depth, u32 k) { return depth * 8u + 2u + k; }
// Where to go on behind a hole: far enough not to find it again.
SORA_HD float behind_hole(float distance) { return distance * 1.000001f + 1e-7f; }

// --- Smooth glass ----------------------------------------------------------------------------

// The density of a direction that had no alternative: against it, light samples count for nothing in mis_power().
SORA_CONSTANT float kDeltaPdf = 1e30f;

// Exact unpolarised Fresnel reflectance. `eta` is the index of refraction on the near side over that on the far one.
// One under total internal reflection. `cos_t` is the cosine of the refracted ray.
struct Refraction {
    float reflectance;
    float cos_t;
};
SORA_HD Refraction fresnel_refraction(float cos_i, float eta) {
    Refraction r;
    float sin2_t = eta * eta * f_max(0.0f, 1.0f - cos_i * cos_i);
    r.reflectance = 1.0f;
    r.cos_t = 0.0f;
    if (sin2_t >= 1.0f) return r;
    r.cos_t = f_sqrt(1.0f - sin2_t);
    float s = (eta * cos_i - r.cos_t) / (eta * cos_i + r.cos_t);
    float p = (cos_i - eta * r.cos_t) / (cos_i + eta * r.cos_t);
    r.reflectance = 0.5f * (s * s + p * p);
    return r;
}

struct GlassSample {
    Vec3 wi;
    bool refracted;
};
// Reflects with the probability of the Fresnel term, else refracts, so the sample has a weight of one. The normal is
// on the side of `wo`.
SORA_HD GlassSample sample_glass(Vec3 n, Vec3 wo, float eta, float u) {
    GlassSample s;
    float cos_i = f_min(dot(n, wo), 1.0f);
    Refraction r = fresnel_refraction(cos_i, eta);
    s.refracted = r.reflectance < 1.0f && u >= r.reflectance;
    s.wi = normalize(s.refracted ? n * (eta * cos_i - r.cos_t) - wo * eta : n * (2.0f * cos_i) - wo);
    return s;
}
// With the shading normal, unless that leads to the wrong side of the surface: then with the geometric one, so that no
// light is lost.
SORA_HD GlassSample sample_glass(Vec3 ng, Vec3 ns, Vec3 wo, float eta, float u) {
    GlassSample s = sample_glass(ns, wo, eta, u);
    float side = dot(ng, s.wi);
    return (s.refracted ? side < 0.0f : side > 0.0f) ? s : sample_glass(ng, wo, eta, u);
}

// Beer-Lambert.
SORA_HD Vec3 absorb(Vec3 absorption, float distance) {
    return vec3(f_exp(-absorption.x * distance), f_exp(-absorption.y * distance), f_exp(-absorption.z * distance));
}

}  // namespace sora

#endif
