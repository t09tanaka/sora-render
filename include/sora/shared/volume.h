// Fog whose density falls off exponentially with height, and its single scattering. Definition:
// docs/RENDERING_CONTRACT.md section 9.
#ifndef SORA_SHARED_VOLUME_H
#define SORA_SHARED_VOLUME_H

#include "sora/shared/sampling.h"

namespace sora {

struct Fog {
    Vec3 scatter_albedo;  // scattered part of what the fog takes out of a ray
    float density;        // extinction per unit of length at base_height; zero for no fog
    Vec3 inscatter_radiance;  // light from everywhere else, the same from all directions
    float height_falloff;     // the density is density * exp(-height_falloff * (y - base_height))
    float base_height;
    float anisotropy_g;  // Henyey-Greenstein, positive for forward scattering
    float pad0, pad1;
};
static_assert(sizeof(Fog) == 48, "Fog layout");
SORA_HD bool operator==(Fog a, Fog b) {
    return a.scatter_albedo == b.scatter_albedo && a.density == b.density &&
           a.inscatter_radiance == b.inscatter_radiance && a.height_falloff == b.height_falloff &&
           a.base_height == b.base_height && a.anisotropy_g == b.anisotropy_g;
}

// Goes to zero far above the ground. Far below it, it stops growing, and is the same everywhere from there on down. All of
// the functions below know about that.
SORA_CONSTANT float kFogLimit = 60.0f;  // of the exponent
SORA_HD float fog_density(Fog f, float y) {
    return f.density * f_exp(f_min(f.height_falloff * (f.base_height - y), kFogLimit));
}

// Integral of the density along a segment, in closed form. That is taken from the lower end, where the fog is densest, so
// that nothing grows on the way: density(low) * (1 - exp(-x)) / rate with x = rate * distance. Rays without an end are
// nothing special.
SORA_HD float fog_depth(Fog f, Vec3 origin, Vec3 direction, float distance) {
    float rate = f_abs(f.height_falloff * direction.y);
    float low = direction.y < 0.0f ? origin.y + direction.y * distance : origin.y;
    // The part at the lower end where the density no longer changes.
    float beyond = f.height_falloff * (f.base_height - low) - kFogLimit, density = fog_density(f, low), even = 0.0f;
    if (beyond > 0.0f) even = beyond < rate * distance ? beyond / rate : distance;
    float rest = f_max(distance - even, 0.0f), x = rate * rest;  // rounding must not make it negative
    even = f_min(even, 1e30f / f_max(density, 1.0f));  // nothing passes, but the depth has to remain a number
    // How long the segment would be if the fog were as dense everywhere.
    float reach = x < 1e-2f ? rest * (1.0f - x * (0.5f - x * (1.0f / 6.0f))) : (1.0f - f_exp(-x)) / rate;
    return density * (even + reach);
}

// Part of the light that passes a segment.
SORA_HD float fog_transmittance(Fog f, Vec3 origin, Vec3 direction, float distance) {
    return f_exp(-fog_depth(f, origin, direction, distance));
}

// Part of the light that does not, exact in thin fog as well, where the difference to one is lost in rounding.
SORA_HD float fog_opacity(Fog f, Vec3 origin, Vec3 direction, float distance) {
    float depth = fog_depth(f, origin, direction, distance);
    return depth < 1e-2f ? depth * (1.0f - depth * (0.5f - depth * (1.0f / 6.0f))) : 1.0f - f_exp(-depth);
}

// Density over solid angle; `cosine` is that of the angle between the old and the new direction of travel.
SORA_HD float phase_hg(float g, float cosine) {
    float d = f_max(1.0f + g * g - 2.0f * g * cosine, 1e-6f);
    return 0.25f * kInvPi * (1.0f - g * g) / (d * f_sqrt(d));
}

// Point on a ray for the light of a given point, with the density of the inverse squared distance to that (Kulla &
// Fajardo 2012, "Importance Sampling Techniques for Path Tracing in Participating Media").
struct DistanceSample {
    float distance;
    float pdf;  // zero when the sample is invalid
};
SORA_HD DistanceSample sample_equiangular(Vec3 origin, Vec3 direction, float t_max, Vec3 light, float u) {
    float nearest = dot(light - origin, direction);
    float d = f_max(length(origin + direction * nearest - light), 1e-4f);
    float a = f_atan(-nearest / d), b = f_atan((t_max - nearest) / d);
    float s = d * f_tan(f_lerp(a, b, u));
    DistanceSample r;
    r.distance = nearest + s;
    // At the end of an endless ray the angle may round to beyond a right one, from where the tangent comes back at the
    // other end.
    bool inside = r.distance >= 0.0f && r.distance <= t_max;
    r.pdf = inside && b > a ? d / ((b - a) * (d * d + s * s)) : 0.0f;
    return r;
}

// Density of sample_equiangular() at a distance between zero and t_max.
SORA_HD float equiangular_pdf(Vec3 origin, Vec3 direction, float t_max, Vec3 light, float distance) {
    float nearest = dot(light - origin, direction);
    float d = f_max(length(origin + direction * nearest - light), 1e-4f);
    float a = f_atan(-nearest / d), b = f_atan((t_max - nearest) / d);
    float s = distance - nearest;
    return b > a ? d / ((b - a) * (d * d + s * s)) : 0.0f;
}

// Both at once.
struct FogPassage {
    float transmittance, opacity;
};
SORA_HD FogPassage fog_passage(Fog f, Vec3 origin, Vec3 direction, float distance) {
    float depth = fog_depth(f, origin, direction, distance);
    FogPassage p;
    p.transmittance = f_exp(-depth);
    p.opacity = depth < 1e-2f ? depth * (1.0f - depth * (0.5f - depth * (1.0f / 6.0f))) : 1.0f - p.transmittance;
    return p;
}

// Density over distance of the points where light on its way along a segment is stopped, given that it is. `opacity` is
// that of the whole segment.
SORA_HD float fog_stop_pdf(Fog f, Vec3 origin, Vec3 direction, float distance, float opacity) {
    if (!(opacity > 0.0f)) return 0.0f;
    return fog_density(f, origin.y + direction.y * distance) * fog_transmittance(f, origin, direction, distance) / opacity;
}

// -log(1 - x) / x for any x below one.
SORA_HD float log_ratio(float x) {
    if (f_abs(x) < 1e-2f) return 1.0f + x * (0.5f + x * (1.0f / 3.0f + x * 0.25f));
    return -f_log(1.0f - x) / x;
}

// Such a point, by the inverse of the distribution in closed form: first the depth that light gets through, then the
// distance at which the fog is that deep. Works for segments without an end, which may still let light pass.
SORA_HD float fog_stop_distance(Fog f, Vec3 origin, Vec3 direction, float t_max, float opacity, float u) {
    float stopped = u * opacity, depth = stopped * log_ratio(stopped);
    float rate = f.height_falloff * direction.y, above = f.height_falloff * (origin.y - f.base_height);
    if (!(opacity > 0.0f)) return t_max;  // so there is a density at the end where the fog is densest
    // The distance in fog that is as dense everywhere as at the origin, and what the change of density makes of it. Where
    // that is little, or the segment short, the two are the same, and samples are spread evenly over very thin fog.
    float here = fog_density(f, origin.y), even = f_min(depth / here, 1e38f), distance;
    if (rate < 0.0f) {
        // From far above, the density at the origin is too small for that distance to be a number.
        distance = depth * -rate < 1e10f * here ? even * log_ratio(rate * even)
                                                : (f_log(depth * -rate) - f_log(f.density) + above) / -rate;
        // Beyond the height where the density stops growing, what is left of the depth takes its share of an even one.
        float limit = f_max((kFogLimit + above) / -rate, 0.0f);
        if (distance > limit) {
            float most = f.density * f_exp(kFogLimit);
            distance = limit + f_max(depth - (most - here) / -rate, 0.0f) / most;
        }
    } else {
        // Upwards, the density only begins to fall at that height.
        float limit = rate > 0.0f ? f_max((-kFogLimit - above) / rate, 0.0f) : 0.0f, rest = even - limit;
        distance = rest > 0.0f ? limit + rest * log_ratio(f_min(rate * rest, 0.99999994f)) : even;
    }
    return f_min(f_max(distance, 0.0f), t_max);
}
SORA_HD DistanceSample sample_fog_transmittance(Fog f, Vec3 origin, Vec3 direction, float t_max, float opacity, float u) {
    DistanceSample r;
    r.distance = fog_stop_distance(f, origin, direction, t_max, opacity, u);
    r.pdf = fog_stop_pdf(f, origin, direction, r.distance, opacity);
    return r;
}

// Point on a segment for the light of a given point: half of the samples look for the light, the other half for the fog
// that shows. The density is that of both together (balance heuristic, Veach & Guibas 1995).
SORA_HD DistanceSample sample_fog_distance(Fog f, Vec3 origin, Vec3 direction, float t_max, float opacity, Vec3 light,
                                           float u) {
    DistanceSample r;
    if (u < 0.5f) {
        r = sample_equiangular(origin, direction, t_max, light, 2.0f * u);
        if (r.pdf > 0.0f) r.pdf = 0.5f * (r.pdf + fog_stop_pdf(f, origin, direction, r.distance, opacity));
    } else {
        r = sample_fog_transmittance(f, origin, direction, t_max, opacity, 2.0f * u - 1.0f);
        if (r.pdf > 0.0f) r.pdf = 0.5f * (r.pdf + equiangular_pdf(origin, direction, t_max, light, r.distance));
    }
    return r;
}

// What becomes of light on its way through the fog: from a source at `way` from the point at `reached` on a ray, where it
// is scattered, back to the origin of the ray. Per unit of length and solid angle, for fog that absorbs nothing.
SORA_HD float fog_scattering(Fog f, Vec3 origin, Vec3 direction, float reached, Vec3 point, Vec3 wi, float way) {
    return fog_density(f, point.y) * phase_hg(f.anisotropy_g, dot(direction, wi)) *
           fog_transmittance(f, origin, direction, reached) * fog_transmittance(f, point, wi, way);
}

// sample_fog_distance() with what else a sample needs to know of the way back from there, and every part of it once.
struct FogPoint {
    float distance;
    float pdf;      // zero when the sample is invalid
    float reached;  // density of the fog there times the light that passes from there to the origin
};
SORA_HD FogPoint sample_fog_point(Fog f, Vec3 origin, Vec3 direction, float t_max, float opacity, Vec3 light, float u) {
    float nearest = dot(light - origin, direction);
    float d = f_max(length(origin + direction * nearest - light), 1e-4f);
    float a = f_atan(-nearest / d), b = f_atan((t_max - nearest) / d), s;
    bool by_light = u < 0.5f, valid = b > a;
    FogPoint r;
    if (by_light) {
        s = d * f_tan(f_lerp(a, b, 2.0f * u));
        r.distance = nearest + s;
        valid = valid && r.distance >= 0.0f && r.distance <= t_max;
    } else {
        r.distance = fog_stop_distance(f, origin, direction, t_max, opacity, 2.0f * u - 1.0f);
        s = r.distance - nearest;
    }
    r.reached = fog_density(f, origin.y + direction.y * r.distance) * fog_transmittance(f, origin, direction, r.distance);
    float by_angle = b > a ? d / ((b - a) * (d * d + s * s)) : 0.0f, by_fog = opacity > 0.0f ? r.reached / opacity : 0.0f;
    if (!by_light) valid = by_fog > 0.0f;
    r.pdf = valid ? 0.5f * (by_angle + by_fog) : 0.0f;
    return r;
}

}  // namespace sora

#endif
