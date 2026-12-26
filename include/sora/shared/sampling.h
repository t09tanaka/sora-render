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
SORA_HD LensRay thin_lens_ray(CameraBasis c, Lens lens, Vec3 direction, Sample2 u) {
    const Sample2 a = sample_aperture(u, lens.blades);
    const Vec3 offset = (normalize(c.right) * a.x + normalize(c.up) * a.y) * lens.radius;
    const Vec3 focus = direction * (lens.focus_distance / dot(direction, c.forward));
    LensRay r;
    r.origin = c.position + offset;
    r.direction = normalize(focus - offset);
    return r;
}

}  // namespace sora

#endif
