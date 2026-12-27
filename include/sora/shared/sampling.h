// Sampling routines, multiple importance sampling weights and the camera model.
#ifndef SORA_SHARED_SAMPLING_H
#define SORA_SHARED_SAMPLING_H

#include "sora/shared/rng.h"
#include "sora/shared/vec.h"

namespace sora {

// Cosine-weighted hemisphere around +z; pdf = cos / pi.
SORA_HD Vec3 sample_cosine_hemisphere(Sample2 u) {
    float r = f_sqrt(u.x);
    float phi = 2.0f * kPi * u.y;
    return vec3(r * f_cos(phi), r * f_sin(phi), f_sqrt(f_max(0.0f, 1.0f - u.x)));
}

// Uniform barycentrics (b1, b2) on a triangle.
SORA_HD Sample2 sample_triangle(Sample2 u) {
    float s = f_sqrt(u.x);
    Sample2 b;
    b.x = s * (1.0f - u.y);
    b.y = s * u.y;
    return b;
}

// After u.x picked a discrete event covering (cdf - pdf, cdf], stretches the leftover to a fresh
// uniform. One 2D sample then drives the pick and the point, which keeps them jointly stratified.
SORA_HD Sample2 reuse_after_pick(Sample2 u, float cdf, float pdf) {
    u.x = f_clamp((u.x - (cdf - pdf)) / pdf, 0.0f, 0.99999994f);
    return u;
}

// Power heuristic (Veach 1997) with exponent two, written so that large pdfs cannot overflow.
SORA_HD float mis_power(float pdf, float other_pdf) {
    if (pdf <= 0.0f) return 0.0f;
    float r = other_pdf / pdf;
    return 1.0f / (1.0f + r * r);
}

// Converts a density over area into one over solid angle.
SORA_HD float area_to_solid_angle(float pdf_area, float distance2, float cos_light) {
    return cos_light > 0.0f ? pdf_area * distance2 / cos_light : 0.0f;
}

struct CameraBasis {
    Vec3 position;
    Vec3 forward;
    Vec3 right;  // scaled by tan(fov/2) * aspect
    Vec3 up;     // scaled by tan(fov/2)
};
static_assert(sizeof(CameraBasis) == 48, "CameraBasis layout");

SORA_HD Vec3 camera_direction(CameraBasis c, float film_x, float film_y, float width, float height) {
    float u = 2.0f * film_x / width - 1.0f;
    float v = 1.0f - 2.0f * film_y / height;
    return normalize(c.forward + c.right * u + c.up * v);
}

// Inverse of camera_direction(): continuous film position of a world point. `depth` is measured
// along `forward`; the point is behind the camera when it is not positive.
struct FilmPoint {
    float x, y, depth;
};
SORA_HD FilmPoint camera_project(CameraBasis c, Vec3 p, float width, float height) {
    Vec3 q = p - c.position;
    FilmPoint r;
    r.depth = dot(q, c.forward);
    float scale = r.depth > 0.0f ? 1.0f / r.depth : 0.0f;
    r.x = 0.5f * width * (1.0f + scale * dot(q, c.right) / dot(c.right, c.right));
    r.y = 0.5f * height * (1.0f - scale * dot(q, c.up) / dot(c.up, c.up));
    return r;
}

// Thin lens of the camera. radius == 0 is the pinhole, and then nothing below is used.
struct Lens {
    float radius;          // of the aperture, in scene units; of a polygon, to its corners
    float focus_distance;  // of the sharp plane, measured along CameraBasis::forward
    u32 blades;            // of the diaphragm: 0 for a round aperture, else 5 to 9
    u32 pad;
};
static_assert(sizeof(Lens) == 16, "Lens layout");

// Uniform point of the unit disk (Shirley and Chiu 1997, concentric map, which keeps strata together),
// or of the regular polygon with `blades` corners on the unit circle, one corner to the right.
SORA_HD Sample2 sample_aperture(Sample2 u, u32 blades) {
    Sample2 r;
    if (blades < 3u) {
        const float a = 2.0f * u.x - 1.0f, b = 2.0f * u.y - 1.0f;
        if (a == 0.0f && b == 0.0f) {
            r.x = r.y = 0.0f;
            return r;
        }
        const bool wide = f_abs(a) > f_abs(b);
        const float radius = wide ? a : b;
        const float phi = wide ? 0.25f * kPi * (b / a) : 0.5f * kPi - 0.25f * kPi * (a / b);
        r.x = radius * f_cos(phi);
        r.y = radius * f_sin(phi);
        return r;
    }
    // u.x picks one of the equal triangles around the centre; what is left of it is used again.
    const float scaled = u.x * (float)blades;
    u32 side = (u32)scaled;
    if (side >= blades) side = blades - 1u;
    u.x = f_clamp(scaled - (float)side, 0.0f, 0.99999994f);
    const Sample2 b = sample_triangle(u);
    const float a0 = 2.0f * kPi * (float)side / (float)blades;
    const float a1 = 2.0f * kPi * (float)(side + 1u) / (float)blades;
    r.x = b.x * f_cos(a0) + b.y * f_cos(a1);
    r.y = b.x * f_sin(a0) + b.y * f_sin(a1);
    return r;
}

// Primary ray through a lens: from a point of the aperture to where the pinhole ray `direction` meets the
// plane of focus.
struct LensRay {
    Vec3 origin, direction;
};
SORA_HD LensRay aperture_ray(CameraBasis c, Lens lens, Vec3 direction, Sample2 a) {
    const Vec3 offset = (normalize(c.right) * a.x + normalize(c.up) * a.y) * lens.radius;
    const Vec3 focus = direction * (lens.focus_distance / dot(direction, c.forward));
    LensRay r;
    r.origin = c.position + offset;
    r.direction = normalize(focus - offset);
    return r;
}
SORA_HD LensRay thin_lens_ray(CameraBasis c, Lens lens, Vec3 direction, Sample2 u) {
    return aperture_ray(c, lens, direction, sample_aperture(u, lens.blades));
}

// What a cinema lens does beyond the thin lens. All zero is a perfect round lens.
struct LensOptics {
    float oval;     // anamorphic squeeze - 1: out-of-focus points are that much taller than wide
    float catseye;  // 0 to 1: optical vignetting, which cuts the aperture towards the edges of the picture
    float k1, k2;   // Brown-Conrady radial distortion, radius 1 in the corners; negative k1 is barrel
};
static_assert(sizeof(LensOptics) == 16, "LensOptics layout");

// camera_direction() through a distorting lens: a point at radius r of the pinhole image appears at
// r (1 + k1 r^2 + k2 r^4), and this solves that for r by Newton's method. scene::validate() keeps the two
// coefficients in the range where it converges.
SORA_HD Vec3 distorted_direction(CameraBasis c, LensOptics o, float film_x, float film_y, float width, float height) {
    if (o.k1 == 0.0f && o.k2 == 0.0f) return camera_direction(c, film_x, film_y, width, height);
    const float u = 2.0f * film_x / width - 1.0f;
    const float v = 1.0f - 2.0f * film_y / height;
    const float tx = length(c.right), ty = length(c.up);
    const float seen = f_sqrt((u * tx * u * tx + v * ty * v * ty) / (tx * tx + ty * ty));
    float r = seen;
    for (int i = 0; i < 12; ++i) {
        const float r2 = r * r;
        r -= (r * (1.0f + o.k1 * r2 + o.k2 * r2 * r2) - seen) / (1.0f + 3.0f * o.k1 * r2 + 5.0f * o.k2 * r2 * r2);
    }
    const float scale = seen > 0.0f ? r / seen : 1.0f;
    return normalize(c.forward + c.right * (u * scale) + c.up * (v * scale));
}

// A point of the aperture as this lens passes it, at (qx, qy) of the picture, of length one in the corners. The
// cat's eye is where the aperture overlaps a second one of its size, shifted by `catseye` of the radius in the
// corners: the disk is mapped into that overlap, so no sample and no light is lost (see --vignette for falloff).
SORA_HD Sample2 shape_aperture(LensOptics o, Sample2 a, float qx, float qy) {
    const float q = f_sqrt(qx * qx + qy * qy);
    if (o.catseye > 0.0f && q > 0.0f) {
        const float d = o.catseye * f_min(q, 1.0f);
        const float ex = qx / q, ey = qy / q;
        const float along = a.x * ex + a.y * ey, across = a.y * ex - a.x * ey;
        const float y = across * f_sqrt(1.0f - 0.25f * d * d);
        const float chord = f_sqrt(f_max(1.0f - across * across, 1e-12f));
        const float x = f_clamp(along / chord, -1.0f, 1.0f) * (f_sqrt(f_max(1.0f - y * y, 0.0f)) - 0.5f * d);
        a.x = x * ex - y * ey;
        a.y = x * ey + y * ex;
    }
    if (o.oval != 0.0f) a.x /= 1.0f + o.oval;
    return a;
}

SORA_HD LensRay thin_lens_ray(CameraBasis c, Lens lens, LensOptics o, Vec3 direction, Sample2 u) {
    Sample2 a = sample_aperture(u, lens.blades);
    if (o.oval != 0.0f || o.catseye != 0.0f) {
        const float depth = dot(direction, c.forward);
        const float tx = length(c.right), ty = length(c.up);
        const float diagonal = f_sqrt(tx * tx + ty * ty);
        a = shape_aperture(o, a, dot(direction, c.right) / (tx * depth * diagonal),
                           dot(direction, c.up) / (ty * depth * diagonal));
    }
    return aperture_ray(c, lens, direction, a);
}

}  // namespace sora

#endif
