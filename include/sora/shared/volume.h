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

// Goes to zero far above the ground. Far below it, where nothing passes anyway, it stops growing.
SORA_HD float fog_density(Fog f, float y) {
    return f.density * f_exp(f_min(f.height_falloff * (f.base_height - y), 60.0f));
}

// Part of the light that passes a segment, by the closed-form integral of the density along it. That is taken from the
// lower end, where the fog is densest, so that nothing grows on the way: tau = density(low) * (1 - exp(-x)) / rate
// with x = rate * distance. Rays without an end are nothing special.
SORA_HD float fog_transmittance(Fog f, Vec3 origin, Vec3 direction, float distance) {
    float rate = f_abs(f.height_falloff * direction.y), x = rate * distance;
    float low = direction.y < 0.0f ? origin.y + direction.y * distance : origin.y;
    // How long the segment would be if the fog were as dense everywhere.
    float reach = x < 1e-2f ? distance * (1.0f - x * (0.5f - x * (1.0f / 6.0f))) : (1.0f - f_exp(-x)) / rate;
    return f_exp(-(fog_density(f, low) * reach));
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

}  // namespace sora

#endif
