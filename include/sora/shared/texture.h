// Texture lookups filtered over what a ray stands for: the footprint of a ray cone, smaller versions of the images and
// the roughness that takes the place of normals too small to be seen. Definition: docs/RENDERING_CONTRACT.md section
// 3.1. The templates take the images of a backend, which have
//     u32 width, height, levels;                   // level k has the size level_side() of these
//     Texel texel(u32 level, u32 x, u32 y);        // linear; roughness, metallic and directions as TextureUse says
//     float spread(u32 level, u32 x, u32 y);       // of normal maps, from level 1 on: see stored_spread()
#ifndef SORA_SHARED_TEXTURE_H
#define SORA_SHARED_TEXTURE_H

#include "sora/shared/surface.h"

namespace sora {

SORA_HD float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : f_pow((c + 0.055f) / 1.055f, 2.4f); }

SORA_HD u32 level_side(u32 side, u32 level) {
    u32 s = side >> level;
    return s > 0u ? s : 1u;
}

// --- Footprints ------------------------------------------------------------------------------

// A path stands for a cone around it. `width` is that of the cone where the ray starts, `spread` what it grows by per
// unit of length.
struct RayCone {
    float width, spread;
};
// The spread around a ray from the camera that stands for a pixel.
SORA_HD float pixel_spread(CameraBasis c, Vec3 direction, u32 height) {
    return 2.0f * length(c.up) / (float)height * dot(direction, c.forward);
}
// The width of the cone behind a scattering event, in units of the root of the solid angle that its density suggests:
// well inside the lobe, so that nothing visible is lost. In the path tracing mode that is BrdfSample::filter_pdf and never
// the density that the ray was drawn with, which may change without changing the image.
SORA_CONSTANT float kBounceCone = 0.25f;
SORA_HD float bounce_spread(float filter_pdf) { return filter_pdf > 0.0f ? kBounceCone / f_sqrt(filter_pdf) : 0.0f; }

// Two sides of a parallelogram around the point that is looked up.
struct TextureFootprint {
    Vec2 a, b;
    float pick;  // from 0 to 1: a random number that takes one of two levels instead of both; negative for both
};
SORA_HD TextureFootprint no_footprint() {
    TextureFootprint f;
    f.a = f.b = vec2(0.0f, 0.0f);
    f.pick = -1.0f;
    return f;
}

// How texture coordinates change over a triangle: edges from its first corner in space and in (u, v).
struct TriangleMap {
    Vec3 edge1, edge2;
    Vec2 uv1, uv2;
};
// ... along the vector v in its plane, where n = cross(edge1, edge2).
SORA_HD Vec2 uv_along(TriangleMap t, Vec3 n, Vec3 v) {
    float n2 = dot(n, n);
    return t.uv1 * (dot(cross(v, t.edge2), n) / n2) + t.uv2 * (dot(cross(t.edge1, v), n) / n2);
}
// Where a cone of the given width around the direction d meets a triangle: an ellipse with the axes `width` and
// `width` / cosine (Akenine-Moeller et al. 2021, "Improved Shader and Texture Level of Detail Using Ray Cones"). Without
// `stretched` a circle is taken instead, which needs one lookup and is never too large: enough where many rays share a
// pixel, because they hit points all along the longer axis.
SORA_HD TextureFootprint cone_footprint(TriangleMap t, Vec3 d, float width, bool stretched, float pick) {
    if (!(width > 0.0f)) return no_footprint();
    Vec3 n = cross(t.edge1, t.edge2), across = cross(n, d);
    float n_length = length(n), across_length = length(across);
    float cosine = stretched ? f_max(f_abs(dot(n, d)) / n_length, 1e-3f) : 1.0f;
    if (!(across_length > 1e-4f * n_length)) {  // face to face, where every direction is as good
        across = t.edge1;
        across_length = length(across);
    }
    across = across / across_length;
    TextureFootprint f;
    f.pick = pick;
    f.a = uv_along(t, n, across * width);
    f.b = uv_along(t, n, cross(n, across) * (width / (n_length * cosine)));
    return f;
}

// --- Filtering -------------------------------------------------------------------------------

// Lookups along the longer side of a footprint. The shorter one decides the level, unless that takes too many.
SORA_CONSTANT float kMaxTaps = 8.0f;
struct Taps {
    Vec2 step;  // the longer side
    u32 count;
};
struct Extent {
    float major, minor;  // in texels
    bool swapped;        // is b the longer one?
};
SORA_HD Extent footprint_extent(TextureFootprint f, u32 width, u32 height) {
    float w = (float)width, h = (float)height;
    float a = f_sqrt(f.a.x * f.a.x * w * w + f.a.y * f.a.y * h * h);
    float b = f_sqrt(f.b.x * f.b.x * w * w + f.b.y * f.b.y * h * h);
    Extent e;
    e.swapped = b > a;
    e.major = f_max(a, b);
    e.minor = f_min(a, b);
    return e;
}
SORA_HD Taps footprint_taps(TextureFootprint f, u32 width, u32 height) {
    Extent e = footprint_extent(f, width, height);
    Taps t;
    t.step = e.swapped ? f.b : f.a;
    t.count = 1u;
    if (e.major > 1.0f) t.count = (u32)f_clamp(f_floor(e.major / f_max(e.minor, 1.0f) + 0.5f), 1.0f, kMaxTaps);
    return t;
}
// Taps for two images at once: those of the one that needs more.
SORA_HD Taps more_taps(Taps a, Taps b) { return b.count > a.count ? b : a; }
SORA_HD Vec2 tap_uv(Vec2 uv, Taps t, u32 k) {
    return t.count == 1u ? uv : uv + t.step * (((float)k + 0.5f) / (float)t.count - 0.5f);
}
// The level whose texels are as large as the part of the footprint that one of `count` lookups stands for. Zero is the
// image itself, which is what everything not smaller than a texel gets.
SORA_HD float footprint_level(TextureFootprint f, u32 width, u32 height, u32 levels, u32 count) {
    Extent e = footprint_extent(f, width, height);
    float size = f_max(e.minor, e.major / (float)count);
    if (!(size > 1.0f)) return 0.0f;
    float level = f_min(f_log2(size), (float)(levels - 1u));
    return f.pick < 0.0f ? level : f_floor(level) + (f.pick < level - f_floor(level) ? 1.0f : 0.0f);
}

template <class Image>
SORA_HD Texel sample_level(Image image, u32 level, Vec2 uv, bool clamp_rows) {
    BilinearTap t = bilinear_tap(uv, level_side(image.width, level), level_side(image.height, level), clamp_rows);
    return mix_texels(t, image.texel(level, t.left, t.top), image.texel(level, t.right, t.top),
                      image.texel(level, t.left, t.bottom), image.texel(level, t.right, t.bottom));
}
template <class Image>
SORA_HD Texel sample_image(Image image, Vec2 uv, float level) {
    u32 k = (u32)level;
    float f = level - (float)k;
    Texel a = sample_level(image, k, uv, false);
    if (!(f > 0.0f)) return a;
    Texel b = sample_level(image, k + 1u, uv, false), r;
    r.color = lerp(a.color, b.color, f);
    r.alpha = f_lerp(a.alpha, b.alpha, f);
    return r;
}

// --- Normals ---------------------------------------------------------------------------------

// Images of directions keep two components, the third is what is missing to a length of one.
SORA_HD Texel direction_texel(float x, float y) {
    float a = 2.0f * x - 1.0f, b = 2.0f * y - 1.0f;
    Texel t;
    t.color = vec3(x, y, 0.5f + 0.5f * f_sqrt(f_max(0.0f, 1.0f - a * a - b * b)));
    t.alpha = 1.0f;
    return t;
}
// What the mean of unit normals has lost in length tells how far they spread (Toksvig 2005, "Mipmapping Normal Maps"):
// the variance of their slopes along either axis is (1 - length) / length, and a microfacet distribution of the width
// alpha has slopes with the variance alpha^2 / 2. So this is what to add to alpha^2.
SORA_HD float spread_of_length(float length) { return 2.0f * (1.0f - length) / f_max(length, 1e-3f); }
SORA_HD float fourth_power(float x) { return (x * x) * (x * x); }
SORA_HD float fourth_root(float x) { return f_sqrt(f_sqrt(x)); }
// Images store the fourth root of the length that is lost. Unlike the spread, that never leaves [0, 1], and the root, which
// is about in units of roughness, keeps small ones apart.
SORA_HD float stored_spread(float length) { return fourth_root(1.0f - length); }
SORA_HD float spread_of_stored(float x) { return spread_of_length(1.0f - fourth_power(x)); }

struct NormalSample {
    Vec3 value;    // as mapped_normal() takes it
    float spread;  // see spread_of_length(); zero in the image itself
};
template <class Image>
SORA_HD float sample_spread_level(Image image, u32 level, Vec2 uv) {
    BilinearTap t = bilinear_tap(uv, level_side(image.width, level), level_side(image.height, level), false);
    float top = f_lerp(image.spread(level, t.left, t.top), image.spread(level, t.right, t.top), t.fx);
    float bottom = f_lerp(image.spread(level, t.left, t.bottom), image.spread(level, t.right, t.bottom), t.fx);
    return spread_of_stored(f_lerp(top, bottom, t.fy));
}
template <class Image>
SORA_HD float sample_spread(Image image, Vec2 uv, float level) {
    if (!(level > 0.0f)) return 0.0f;
    u32 k = (u32)level;
    float f = level - (float)k;
    float a = k == 0u ? 0.0f : sample_spread_level(image, k, uv);
    return f > 0.0f ? f_lerp(a, sample_spread_level(image, k + 1u, uv), f) : a;
}
template <class Image>
SORA_HD NormalSample sample_normals(Image image, Vec2 uv, TextureFootprint f) {
    Taps taps = footprint_taps(f, image.width, image.height);
    float level = footprint_level(f, image.width, image.height, image.levels, taps.count);
    NormalSample s;
    if (taps.count == 1u) {
        s.value = sample_image(image, uv, level).color;
        s.spread = sample_spread(image, uv, level);
        return s;
    }
    Vec3 sum = vec3(0.0f);
    s.spread = 0.0f;
    for (u32 k = 0u; k < taps.count; ++k) {
        Vec2 at = tap_uv(uv, taps, k);
        sum = sum + normalize(sample_image(image, at, level).color * 2.0f - vec3(1.0f));
        s.spread += sample_spread(image, at, level) / (float)taps.count;
    }
    // The normals of the lookups differ from each other, too.
    float size = length(sum);
    s.value = size > 0.0f ? sum * (0.5f / size) + vec3(0.5f) : vec3(0.5f, 0.5f, 1.0f);
    s.spread += spread_of_length(f_min(size / (float)taps.count, 1.0f));
    return s;
}
// The surface with normals that spread within a footprint: wider highlights in place of a flicker of narrow ones.
SORA_HD Material with_spread(Material m, float spread) {
    float s = spread * m.normal_strength * m.normal_strength;  // slopes grow with the strength
    if (!(s > 0.0f)) return m;
    m.roughness = f_min(fourth_root(fourth_power(m.roughness) + s), 1.0f);
    m.clearcoat_roughness = f_min(fourth_root(fourth_power(m.clearcoat_roughness) + s), 1.0f);
    return m;
}

// --- Materials -------------------------------------------------------------------------------

// The material on average over a footprint, holes left out: what is not there has no colour. Only the width of highlights
// has no meaningful mean; that of their squared widths, alpha^2, keeps the variance of the slopes. `images.image(i)` is
// the image that a material refers to by i. The emission is filtered only on request, because light samples see the
// image itself.
template <class Images>
SORA_HD Taps taps_for(Images images, u32 texture, TextureFootprint f, Taps taps) {
    if (texture == kNoTexture) return taps;
    return more_taps(taps, footprint_taps(f, images.image(texture).width, images.image(texture).height));
}
template <class Image>
SORA_HD Texel sample_part(Image image, Vec2 uv, TextureFootprint f, u32 count) {  // one of `count` lookups
    return sample_image(image, uv, footprint_level(f, image.width, image.height, image.levels, count));
}
template <class Images>
SORA_HD Material textured(Images images, Material m, Vec2 uv, TextureFootprint f, bool filter_emission) {
    u32 glow = filter_emission ? m.emission_tex : kNoTexture;
    if (m.emission_tex != kNoTexture && !filter_emission)
        m.emission = m.emission * sample_level(images.image(m.emission_tex), 0u, uv, false).color;
    Taps taps;
    taps.step = f.a;
    taps.count = 1u;
    taps = taps_for(images, m.base_color_tex, f, taps);
    taps = taps_for(images, m.roughness_tex, f, taps);
    taps = taps_for(images, m.metallic_tex, f, taps);
    taps = taps_for(images, glow, f, taps);

    Vec3 color = vec3(0.0f), emission = vec3(0.0f);
    float roughness = 0.0f, metallic = 0.0f, solid = 0.0f;
    for (u32 k = 0u; k < taps.count; ++k) {
        Vec2 at = tap_uv(uv, taps, k);
        float there = 1.0f;
        if (m.base_color_tex != kNoTexture) {
            Texel t = sample_part(images.image(m.base_color_tex), at, f, taps.count);
            if (taps.count > 1u) there = f_max(coverage(m, t.alpha), 1e-4f);  // so that a mean exists where all is hole
            color = color + t.color * there;
        }
        if (m.roughness_tex != kNoTexture) {
            float r = sample_part(images.image(m.roughness_tex), at, f, taps.count).color.x;
            roughness += taps.count > 1u ? fourth_power(r) * there : r;
        }
        if (m.metallic_tex != kNoTexture)
            metallic += sample_part(images.image(m.metallic_tex), at, f, taps.count).color.x * there;
        if (glow != kNoTexture)
            emission = emission + sample_part(images.image(glow), at, f, taps.count).color * there;
        solid += there;
    }
    if (taps.count > 1u) {
        color = color / solid;
        roughness = fourth_root(roughness / solid);
        metallic = metallic / solid;
        emission = emission / solid;
    }
    if (m.base_color_tex != kNoTexture) m.base_color = m.base_color * color;
    if (m.roughness_tex != kNoTexture) m.roughness = m.roughness * roughness;
    if (m.metallic_tex != kNoTexture) m.metallic = m.metallic * metallic;
    if (glow != kNoTexture) m.emission = m.emission * emission;
    return m;
}

}  // namespace sora

#endif
