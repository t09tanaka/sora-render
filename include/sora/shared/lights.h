// Light from outside the scene that is worth aiming at, the environment map and the sun, and lamps that do not shine
// the same in all directions. Definition: docs/RENDERING_CONTRACT.md section 2. The fast mode takes its sun and spots.
#ifndef SORA_SHARED_LIGHTS_H
#define SORA_SHARED_LIGHTS_H

#include "sora/shared/wave_types.h"

namespace sora {

// --- Choosing between lamps, map and sun -----------------------------------------------------

// Chances of a light sample to go to the lamps, the map and the sun. They add up to one, or to zero without any light.
struct SkyLights {
    float lamp_share, map_share, sun_share;
    float sun_chord2;  // squared distance on the unit sphere from the centre of the sun to its edge
    Vec3 sun_direction;
    u32 map_width;
    Vec3 sun_radiance;
    u32 map_height;
};
static_assert(sizeof(SkyLights) == 48, "SkyLights layout");

SORA_CONSTANT u32 kFromLamps = 0u;
SORA_CONSTANT u32 kFromMap = 1u;
SORA_CONSTANT u32 kFromSun = 2u;

// Thresholds of the alias tables, one 2D decision per bounce, beyond all other dimensions.
SORA_CONSTANT u32 kDimSkyTable = 1024u;

struct LightChoice {
    u32 source;
    float share;
    Sample2 u;  // as good as new
};
SORA_HD LightChoice choose_light(SkyLights s, Sample2 u) {
    LightChoice c;
    float end = s.lamp_share;
    c.source = kFromLamps;
    c.share = s.lamp_share;
    if (u.x >= end) {
        end += s.map_share;
        c.source = kFromMap;
        c.share = s.map_share;
    }
    if (u.x >= end) {
        end += s.sun_share;
        c.source = kFromSun;
        c.share = s.sun_share;
    }
    c.u = u;
    if (c.share > 0.0f) c.u = reuse_after_pick(u, end, c.share);
    return c;
}

// --- Environment map -------------------------------------------------------------------------

// One entry of the tables that choose a texel, by Vose's alias method: first one for the row with an entry per row,
// then one for the column with an entry per texel, row by row. A texel counts with the brightest of the 3 x 3 texels
// around it, all that bilinear interpolation can bring into it, so no point is much brighter than its chance suggests.
struct SkyTexel {
    float threshold;
    u32 alias;
    float density;  // of a texel, over the unit square of uv
};
static_assert(sizeof(SkyTexel) == 12, "SkyTexel layout");

struct TableSlot {
    u32 index;
    float fraction;  // position inside
};
SORA_HD TableSlot table_slot(float u, u32 count) {
    float scaled = u * (float)count;
    TableSlot s;
    s.index = (u32)scaled;
    if (s.index >= count) s.index = count - 1u;
    s.fraction = f_clamp(scaled - (float)s.index, 0.0f, 0.99999994f);
    return s;
}
SORA_HD Vec2 texel_uv(u32 column, u32 row, float fx, float fy, u32 width, u32 height) {
    return vec2(((float)column + fx) / (float)width, 1.0f - ((float)row + fy) / (float)height);
}
SORA_HD u32 texel_at(Vec2 uv, u32 width, u32 height) {
    return table_slot(1.0f - uv.y, height).index * width + table_slot(uv.x, width).index;
}
// Density over solid angle in direction d, whose texel has the given density over uv.
SORA_HD float map_pdf(float density, Vec3 d) {
    return density / (2.0f * kPi * kPi * f_max(f_sqrt(d.x * d.x + d.z * d.z), 1e-7f));
}

// --- Sun -------------------------------------------------------------------------------------

// The cosine to the edge of the sun is 0.99999, too close to one for floats to tell where the edge is. Chords are
// exact, and equal areas in chord^2 are equal solid angles: the disc covers pi * sun_chord2.
SORA_HD bool in_sun(SkyLights s, Vec3 d) {
    Vec3 chord = d - s.sun_direction;
    return dot(chord, chord) < s.sun_chord2;
}
SORA_HD float sun_pdf(SkyLights s) { return kInvPi / s.sun_chord2; }
SORA_HD Vec3 sample_sun(SkyLights s, Sample2 u) {
    Sample2 p = sample_aperture(u, 0u);
    float chord2 = (p.x * p.x + p.y * p.y) * s.sun_chord2;
    float scale = f_sqrt(s.sun_chord2 * f_max(1.0f - 0.25f * chord2, 0.0f));
    return normalize(to_world(make_frame(s.sun_direction), vec3(p.x * scale, p.y * scale, 1.0f - 0.5f * chord2)));
}

// Light of the sun that the fog along a segment scatters towards its start, if nothing hides the sun from `point`. The
// points are where the fog stops light that comes along the segment, so all that is left to vary is the way to the sun.
// `opacity` is that of the whole segment. In fog that does not thin out with height, no light of the sun arrives.
struct FogSun {
    Vec3 point, direction;
    Vec3 radiance;  // for fog that absorbs nothing; black if there is no sample
};
SORA_HD FogSun sample_fog_sun(Fog f, SkyLights sky, Vec3 origin, Vec3 direction, float t_max, float opacity, float along,
                              Sample2 disc) {
    FogSun s;
    DistanceSample d = sample_fog_transmittance(f, origin, direction, t_max, opacity, along);
    s.point = origin + direction * d.distance;
    s.direction = sample_sun(sky, disc);
    s.radiance = vec3(0.0f);
    if (d.pdf > 0.0f)
        s.radiance = sky.sun_radiance * (fog_scattering(f, origin, direction, d.distance, s.point, s.direction, 1e30f) /
                                         (d.pdf * sun_pdf(sky)));
    return s;
}

// --- Spots -----------------------------------------------------------------------------------

SORA_CONSTANT u32 kMaxSpotCurve = 32u;

// Factor on the emission of a material, by the angle to the normal of the lamp. One for every material.
struct EmissionProfile {
    float beam_cos;     // full brightness inside this cone,
    float falloff_cos;  // none outside of this one, and a smooth step in between
    u32 curve_count;    // zero for none, else the values from the normal to the plane of the lamp, evenly spaced
    float gobo_period;   // zero for none; width of a slit and a bar on a wall at distance one
    float gobo_open;     // share of the slits
    float gobo_softness;
    float gobo_cos, gobo_sin;  // direction across the bars
    float curve[kMaxSpotCurve];
    u32 hidden;  // one if rays from the camera pass through the lamp
};
static_assert(sizeof(EmissionProfile) == 164, "EmissionProfile layout");

// `n` is the normal of the lamp, `axis` the x axis of its instance, along which bars are counted, and `d` points away
// from the lamp.
SORA_HD float emission_shape(EmissionProfile p, Vec3 n, Vec3 axis, Vec3 d) {
    float c = f_min(dot(n, d), 1.0f);
    if (!(c > 0.0f) || c <= p.falloff_cos) return 0.0f;
    float shape = 1.0f;
    if (c < p.beam_cos) {
        float s = (c - p.falloff_cos) / (p.beam_cos - p.falloff_cos);
        shape = s * s * (3.0f - 2.0f * s);
    }
    if (p.curve_count > 1u) {
        float x = f_acos(c) * 2.0f * kInvPi * (float)(p.curve_count - 1u);
        u32 i = (u32)x;
        if (i > p.curve_count - 2u) i = p.curve_count - 2u;
        shape *= f_lerp(p.curve[i], p.curve[i + 1u], f_clamp(x - (float)i, 0.0f, 1.0f));
    }
    if (p.gobo_period > 0.0f) {
        Vec3 t = axis - n * dot(axis, n);
        t = dot(t, t) > 1e-8f * dot(axis, axis) ? normalize(t) : make_frame(n).t;
        float across = (dot(d, t) * p.gobo_cos + dot(d, cross(n, t)) * p.gobo_sin) / c;
        // From zero in the middle of a slit to one in the middle of a bar.
        float x = 2.0f * f_abs(fraction(across / p.gobo_period + 0.5f) - 0.5f);
        float soft = p.gobo_softness * f_min(p.gobo_open, 1.0f - p.gobo_open);
        float s = soft > 0.0f ? f_clamp((p.gobo_open + soft - x) / (2.0f * soft), 0.0f, 1.0f) : (x < p.gobo_open ? 1.0f : 0.0f);
        shape *= s * s * (3.0f - 2.0f * s);
    }
    return shape;
}

}  // namespace sora

#endif
