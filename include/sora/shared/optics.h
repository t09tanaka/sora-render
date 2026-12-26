// What the lens and the film add to scene-linear light: bloom, halation, natural vignetting and lateral chromatic
// aberration. By-value arithmetic only, on images of any kind that offers width(), height() and at(x, y), so the
// CPU and Metal build the same pictures from the same source.
//
// Glow comes from a pyramid. Level 0 has half the resolution of the picture and holds the light above the
// threshold; every further level is a smoothed half of the one before. Adding them up again from the coarsest
// to level 0 gives a glow with a sharp core and a wide tail whose size is tied to that of the picture.
#ifndef SORA_SHARED_OPTICS_H
#define SORA_SHARED_OPTICS_H

#include "sora/shared/vec.h"

namespace sora {

SORA_CONSTANT u32 kMaxGlowLevels = 6u;
// Relative shift of the red and blue images in the corners at chromatic aberration 1.
SORA_CONSTANT float kLateralShift = 0.006f;

struct OpticsParams {
    float bloom, threshold, halation, vignette;
    float chromatic;
    float tan_x, tan_y;  // tangents of half the field of view
    u32 levels;          // of the glow pyramid, 0 without glow
    u32 width, height;   // of the picture
    u32 pad0, pad1;
};
static_assert(sizeof(OpticsParams) == 48, "OpticsParams layout");

SORA_HD u32 glow_levels(u32 height) {
    u32 levels = 1u;
    while (levels < kMaxGlowLevels && (height >> (levels + 4u)) > 0u) ++levels;
    return levels;
}
// Size of one side of level k, for k = 0 half of the picture\x27s, rounded up.
SORA_HD u32 glow_side(u32 side, u32 k) {
    for (u32 i = 0u; i <= k; ++i) side = (side + 1u) >> 1;
    return side;
}

// The part of a colour above the luminance threshold; its hue is kept. Values that are not numbers give nothing,
// or one bad pixel would spread over the whole picture.
SORA_HD Vec3 bright_pass(Vec3 c, float threshold) {
    const float y = luminance(c);
    if (!(y > threshold) || !(y < 1e30f)) return vec3(0.0f);
    return c * ((y - threshold) / y);
}

// Pixel (x, y) of level 0: the mean of the bright parts of the four picture pixels it covers.
template <class Image>
SORA_HD Vec3 glow_extract(Image picture, u32 x, u32 y, float threshold) {
    Vec3 sum = vec3(0.0f);
    for (u32 k = 0u; k < 4u; ++k)
        sum = sum + bright_pass(picture.at((int)(2u * x + (k & 1u)), (int)(2u * y + (k >> 1))), threshold);
    return sum * 0.25f;
}

// Pixel (x, y) of the next coarser level: weights 1 3 3 1 along both axes, centred between pixels 2x and 2x + 1.
template <class Image>
SORA_HD Vec3 glow_down(Image fine, u32 x, u32 y) {
    Vec3 sum = vec3(0.0f);
    for (int j = 0; j < 4; ++j) {
        Vec3 row = vec3(0.0f);
        for (int i = 0; i < 4; ++i)
            row = row + fine.at(2 * (int)x - 1 + i, 2 * (int)y - 1 + j) * (i == 0 || i == 3 ? 0.125f : 0.375f);
        sum = sum + row * (j == 0 || j == 3 ? 0.125f : 0.375f);
    }
    return sum;
}

// Bilinear value at a position in pixels, pixel centres at .5, clamped at the edges.
template <class Image>
SORA_HD Vec3 sample_bilinear(Image image, float x, float y) {
    const float px = f_clamp(x - 0.5f, 0.0f, (float)(image.width() - 1u));
    const float py = f_clamp(y - 0.5f, 0.0f, (float)(image.height() - 1u));
    const int x0 = (int)px, y0 = (int)py;
    const float fx = px - (float)x0, fy = py - (float)y0;
    const Vec3 top = lerp(image.at(x0, y0), image.at(x0 + 1, y0), fx);
    const Vec3 bottom = lerp(image.at(x0, y0 + 1), image.at(x0 + 1, y0 + 1), fx);
    return lerp(top, bottom, fy);
}

// Pixel (x, y) of a level with the coarser levels added, a 3 x 3 tent around the matching position.
template <class Image>
SORA_HD Vec3 glow_up(Image coarse, Vec3 fine, u32 x, u32 y) {
    const float cx = 0.5f * ((float)x + 0.5f), cy = 0.5f * ((float)y + 0.5f);
    Vec3 sum = vec3(0.0f);
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i)
            sum = sum + sample_bilinear(coarse, cx + (float)i, cy + (float)j) *
                            (float)((2 - (i < 0 ? -i : i)) * (2 - (j < 0 ? -j : j)));
    return fine + sum * (1.0f / 16.0f);
}

// The light of the picture at a position in pixels, glow included. `bloom` is level 0 after all levels have been
// added up, `halo` level 1, which holds only the wider ones; with a single level it is level 0 as well.
template <class Image>
SORA_HD Vec3 glowing_light(OpticsParams p, Image picture, Image bloom, Image halo, float x, float y) {
    Vec3 light = sample_bilinear(picture, x, y);
    if (p.levels == 0u) return light;
    if (p.bloom > 0.0f) light = light + sample_bilinear(bloom, 0.5f * x, 0.5f * y) * (p.bloom / (float)p.levels);
    if (p.halation > 0.0f) {
        const float scale = p.levels > 1u ? 0.25f : 0.5f;
        const float count = p.levels > 1u ? (float)(p.levels - 1u) : 1.0f;
        const float strength = p.halation * luminance(sample_bilinear(halo, scale * x, scale * y)) / count;
        // Red light passes the emulsion layers furthest, hardly any blue comes back.
        light = light + vec3(1.0f, 0.25f, 0.05f) * strength;
    }
    return light;
}

// Pixel (x, y) as it reaches the display transform.
template <class Image>
SORA_HD Vec3 optics_pixel(OpticsParams p, Image picture, Image bloom, Image halo, u32 x, u32 y) {
    const float px = (float)x + 0.5f, py = (float)y + 0.5f;
    const float half_w = 0.5f * (float)p.width, half_h = 0.5f * (float)p.height;
    const float dx = px - half_w, dy = py - half_h;
    Vec3 light = glowing_light(p, picture, bloom, halo, px, py);
    if (p.chromatic > 0.0f) {
        // Grows with the square of the distance from the centre, one in the corners.
        const float shift =
            p.chromatic * kLateralShift * (dx * dx + dy * dy) / (half_w * half_w + half_h * half_h);
        light.x = glowing_light(p, picture, bloom, halo, half_w + dx * (1.0f - shift), half_h + dy * (1.0f - shift)).x;
        light.z = glowing_light(p, picture, bloom, halo, half_w + dx * (1.0f + shift), half_h + dy * (1.0f + shift)).z;
    }
    if (p.vignette > 0.0f) {
        const float u = dx / half_w * p.tan_x, v = dy / half_h * p.tan_y;
        const float cos2 = 1.0f / (1.0f + u * u + v * v);
        light = light * (1.0f - p.vignette * (1.0f - cos2 * cos2));
    }
    return light;
}

}  // namespace sora

#endif
