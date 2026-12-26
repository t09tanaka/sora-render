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

}  // namespace sora

#endif
