// Display transforms: AgX, film stocks and plain sRGB. AgX is by Troy Sobotka; matrices and the polynomial fit of
// the default contrast curve follow the widely used minimal formulation by Benjamin Wrensch
// (Copyright (c) 2024 Missing Deadlines, MIT License; see THIRD-PARTY-NOTICES).
#ifndef SORA_SHARED_TONEMAP_H
#define SORA_SHARED_TONEMAP_H

#include "sora/shared/film.h"
#include "sora/shared/vec.h"

namespace sora {

SORA_HD float agx_contrast(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 +
           0.1191f * x - 0.00232f;
}

SORA_HD float agx_encode(float x) {
    const float min_ev = -12.47393f;
    const float max_ev = 4.026069f;
    float ev = f_clamp(f_log2(f_max(x, 1e-10f)), min_ev, max_ev);
    return agx_contrast((ev - min_ev) / (max_ev - min_ev));
}

// Linear Rec. 709 scene radiance to display-encoded (sRGB-like) values in [0, 1].
SORA_HD Vec3 tonemap_agx(Vec3 c, float exposure_scale) {
    c = c * exposure_scale;
    Vec3 v = vec3(0.842479062253094f, 0.0423282422610123f, 0.0423756549057051f) * c.x +
             vec3(0.0784335999999992f, 0.878468636469772f, 0.0784336f) * c.y +
             vec3(0.0792237451477643f, 0.0791661274605434f, 0.879142973793104f) * c.z;
    v = vec3(agx_encode(v.x), agx_encode(v.y), agx_encode(v.z));
    Vec3 o = vec3(1.19687900512017f, -0.0528968517574562f, -0.0529716355144438f) * v.x +
             vec3(-0.0980208811401368f, 1.15190312990417f, -0.0980434501171241f) * v.y +
             vec3(-0.0990297440797205f, -0.0989611768448433f, 1.15107367264116f) * v.z;
    return vec3(f_clamp(o.x, 0.0f, 1.0f), f_clamp(o.y, 0.0f, 1.0f), f_clamp(o.z, 0.0f, 1.0f));
}

// --- Film development --------------------------------------------------------------------------------
// The other display transform: scene-linear light to exposure in stops around 18% grey, then one S-shaped
// characteristic curve per layer, as of a negative and its print. The stocks are presets by eye, not measurements
// of any real film, and work on Rec. 709 primaries.

SORA_CONSTANT u32 kFilmOff = 0u;  // AgX
SORA_CONSTANT u32 kFilmNeutral = 1u;
SORA_CONSTANT u32 kFilmVision500T = 2u;
SORA_CONSTANT u32 kFilmVision250D = 3u;
SORA_CONSTANT u32 kFilmBleachBypass = 4u;
SORA_CONSTANT u32 kFilmLog = 5u;  // no curve: ARRI LogC, for a .cube print LUT that takes it
SORA_CONSTANT u32 kFilmLogAwg3 = 6u;  // the same with the primaries that such a LUT usually expects as well
SORA_CONSTANT u32 kFilmStandard = 7u;  // no film at all: plain sRGB, see tonemap_standard()

// ARRI LogC3, exposure index 800.
SORA_HD float logc3_encode(float x) {
    return x > 0.010591f ? 0.247190f * f_log2(5.555556f * x + 0.052272f) * 0.30102999566398120f + 0.385537f
                         : 5.367655f * x + 0.092809f;
}

// Linear Rec. 709 to linear ARRI Wide Gamut 3. Both have the white of D65, so greys stay as they are; the rows add up to
// one. No colour of the smaller gamut becomes negative in the larger one.
SORA_HD Vec3 rec709_to_awg3(Vec3 c) {
    return vec3(0.6313210225f * c.x + 0.2708007273f * c.y + 0.0978782502f * c.z,
                0.0368199337f * c.x + 0.7930369660f * c.y + 0.1701431002f * c.z,
                0.0173697319f * c.x + 0.1487891849f * c.y + 0.8338410832f * c.z);
}

SORA_HD float film_log_code(float x) { return f_clamp(logc3_encode(f_min(f_max(x, 0.0f), 1e6f)), 0.0f, 1.0f); }

struct FilmStock {
    float slope;          // of the print at middle grey, in display units per stop
    Vec3 toe, shoulder;   // hardness of both ends of each layer: larger gives darker shadows, brighter highlights
    float crosstalk;      // interimage effect: pushes the layers apart, greys stay grey
    float saturation;     // of the print
};

SORA_HD FilmStock film_stock(u32 stock) {
    FilmStock s;
    s.slope = 0.135f;
    s.toe = vec3(2.4f);
    s.shoulder = vec3(1.5f);
    s.crosstalk = 0.08f;
    s.saturation = 1.0f;
    if (stock == kFilmVision500T) {
        s.slope = 0.128f;
        s.toe = vec3(2.7f, 2.4f, 2.0f);
        s.shoulder = vec3(1.7f, 1.5f, 1.3f);
        s.crosstalk = 0.12f;
    } else if (stock == kFilmVision250D) {
        s.slope = 0.14f;
        s.toe = vec3(2.5f, 2.5f, 2.4f);
        s.shoulder = vec3(1.6f, 1.5f, 1.45f);
        s.crosstalk = 0.14f;
        s.saturation = 1.05f;
    } else if (stock == kFilmBleachBypass) {
        s.slope = 0.17f;
        s.toe = vec3(2.8f);
        s.shoulder = vec3(1.8f);
        s.crosstalk = 0.04f;
        s.saturation = 0.45f;
    }
    return s;
}

// Display value of middle grey, sRGB of 0.18.
SORA_CONSTANT float kFilmPivot = 0.46135613f;

// x / (1 + x^n)^(1/n): slope one at zero, levels off at one.
SORA_HD float film_soft_clip(float x, float n) { return x * f_pow(1.0f + f_pow(x, n), -1.0f / n); }

// One layer: stops around middle grey to display value. Through the pivot with a slope of about `slope`; kFilmRange
// stops above it the print is white, as far below it black.
SORA_CONSTANT float kFilmRange = 10.0f;
SORA_HD float film_end(float stops, float steepness, float hardness) {
    return f_min(film_soft_clip(stops * steepness, hardness) / film_soft_clip(kFilmRange * steepness, hardness), 1.0f);
}
SORA_HD float film_curve(float stops, float slope, float toe, float shoulder) {
    if (stops >= 0.0f) return kFilmPivot + (1.0f - kFilmPivot) * film_end(stops, slope / (1.0f - kFilmPivot), shoulder);
    return kFilmPivot - kFilmPivot * film_end(-stops, slope / kFilmPivot, toe);
}

// Exposure in stops around middle grey. NaN and negative light count as none.
SORA_HD float film_stops(float x) { return f_clamp(f_log2(f_max(x, 1e-9f) / 0.18f), -24.0f, 16.0f); }

SORA_HD Vec3 film_develop(u32 stock, Vec3 c, float exposure_scale) {
    c = c * exposure_scale;
    if (stock == kFilmLogAwg3) c = rec709_to_awg3(c);
    if (stock == kFilmLog || stock == kFilmLogAwg3) {
        return vec3(film_log_code(c.x), film_log_code(c.y), film_log_code(c.z));
    }
    const FilmStock s = film_stock(stock);
    const Vec3 ev = vec3(film_stops(c.x), film_stops(c.y), film_stops(c.z));
    // The layers act on each other only where the negative holds detail.
    const Vec3 near = vec3(f_clamp(ev.x, -6.0f, 6.0f), f_clamp(ev.y, -6.0f, 6.0f), f_clamp(ev.z, -6.0f, 6.0f));
    const float mean = (near.x + near.y + near.z) / 3.0f;
    const Vec3 layers = ev + (near - vec3(mean)) * s.crosstalk;
    Vec3 d = vec3(film_curve(layers.x, s.slope, s.toe.x, s.shoulder.x),
                  film_curve(layers.y, s.slope, s.toe.y, s.shoulder.y),
                  film_curve(layers.z, s.slope, s.toe.z, s.shoulder.z));
    if (s.saturation != 1.0f) {
        const float y = luminance(d);
        d = vec3(y) + (d - vec3(y)) * s.saturation;
    }
    return vec3(f_clamp(d.x, 0.0f, 1.0f), f_clamp(d.y, 0.0f, 1.0f), f_clamp(d.z, 0.0f, 1.0f));
}

// What is between zero and one, in sRGB. Colours of drawings and pastels arrive as they are; whatever is brighter than one
// is cut off, channel by channel.
SORA_HD Vec3 tonemap_standard(Vec3 c, float exposure_scale) {
    return vec3(srgb_encode(c.x * exposure_scale), srgb_encode(c.y * exposure_scale), srgb_encode(c.z * exposure_scale));
}

// AgX, or the film if one is asked for.
SORA_HD Vec3 photographic_transform(u32 film, Vec3 c, float exposure_scale) {
    return film == kFilmOff ? tonemap_agx(c, exposure_scale) : film_develop(film, c, exposure_scale);
}

// Scene-linear light to the display-encoded picture.
SORA_HD Vec3 display_transform(u32 film, Vec3 c, float exposure_scale) {
    return film == kFilmStandard ? tonemap_standard(c, exposure_scale) : photographic_transform(film, c, exposure_scale);
}

SORA_HD u32 quantize_unorm8(float x) { return (u32)(f_clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f); }

}  // namespace sora

#endif
