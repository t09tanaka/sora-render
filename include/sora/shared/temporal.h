// Reuse of the frames before in sequences of the path tracer: which old pixels show the surface of a new one, and for how
// many samples their light still counts. Definition: docs/RENDERING_CONTRACT.md section 2.6. A biased filter, unlike all else
// in that mode.
//
// Light is compared as range(), on a scale from 0 to 1, where the noise of a few samples is about as strong upwards as
// downwards. In linear light a clamp would cut off the rare bright paths but not the many dark ones, and the image would
// darken from frame to frame.
#ifndef SORA_SHARED_TEMPORAL_H
#define SORA_SHARED_TEMPORAL_H

#include "sora/shared/filter.h"
#include "sora/shared/sampling.h"

namespace sora {

// What the ray through the middle of a pixel meets, in the middle of the shutter interval.
struct SeenSurface {
    Vec3 position;  // or the direction of the ray where it meets nothing
    u32 surface;    // see pack_surface(), or kNoSurface
};
static_assert(sizeof(SeenSurface) == 16, "SeenSurface layout");
SORA_CONSTANT u32 kNoSurface = 0xffffffffu;  // no such normal exists

// Light that a pixel has gathered, and the number of samples it stands for.
struct GatheredLight {
    Vec3 radiance;
    float samples;
};
static_assert(sizeof(GatheredLight) == 16, "GatheredLight layout");

SORA_CONSTANT int kRegionRadius = 2;  // the light around a pixel is judged in a square of 5 x 5
SORA_CONSTANT float kReusedPlane = 0.005f;  // of the distance from the camera
SORA_CONSTANT float kReusedNormal = 0.9f;        // cosine

// Where a point appears in the picture of a lens with distortion: the inverse of distorted_direction().
SORA_HD FilmPoint film_position(CameraBasis c, LensOptics o, Vec3 p, float width, float height) {
    FilmPoint f = camera_project(c, p, width, height);
    if (o.k1 == 0.0f && o.k2 == 0.0f) return f;
    const float u = 2.0f * f.x / width - 1.0f, v = 1.0f - 2.0f * f.y / height;
    const float tx = length(c.right), ty = length(c.up);
    const float r2 = (u * tx * u * tx + v * ty * v * ty) / (tx * tx + ty * ty);
    const float scale = 1.0f + o.k1 * r2 + o.k2 * r2 * r2;
    f.x = 0.5f * width * (1.0f + u * scale);
    f.y = 0.5f * height * (1.0f - v * scale);
    return f;
}

// Does the old pixel show the surface that was at `position` with the normal of `surface`, `distance` away from the camera?
SORA_HD bool shows_surface(SeenSurface old, Vec3 position, u32 surface, float distance) {
    if (surface == kNoSurface || old.surface == kNoSurface) return surface == old.surface;
    if (!same_instance(surface, old.surface)) return false;
    const Vec3 normal = surface_normal(surface);
    return dot(normal, surface_normal(old.surface)) >= kReusedNormal &&
           on_same_plane(position, normal, old.position, distance, kReusedPlane);
}

// A film coordinate between the middles of two pixels: the one before it and how far it is past that. What stands still
// falls on a middle exactly, so that nothing blurs it.
struct FilmCell {
    int first;
    float past;
};
SORA_HD FilmCell film_cell(float x) {
    const float at = x - 0.5f, nearest = f_floor(at + 0.5f);
    FilmCell c;
    if (f_abs(at - nearest) < 0.01f) {
        c.first = (int)nearest;
        c.past = 0.0f;
        return c;
    }
    c.first = (int)f_floor(at);
    c.past = at - f_floor(at);
    return c;
}
// Weight of the k-th of the pixels first - 1 to first + 2. Keeps detail that a mean of two would lose a little of in every
// frame.
SORA_HD float catmull_rom(float t, int k) {
    if (k == 0) return t * (-0.5f + t * (1.0f - 0.5f * t));
    if (k == 1) return 1.0f + t * t * (-2.5f + 1.5f * t);
    if (k == 2) return t * (0.5f + t * (2.0f - 1.5f * t));
    return t * t * (-0.5f + 0.5f * t);
}

SORA_HD Vec3 to_range(Vec3 c, float exposure) {
    const Vec3 x = c * exposure;
    return x / (1.0f + max_component(x));
}
SORA_HD Vec3 from_range(Vec3 c, float exposure) { return c / (f_max(1.0f - max_component(c), 1e-6f) * exposure); }

// The light around a pixel, of its own surface: the new one, and by how much it differs from the old one. That difference
// has no texture in it, which is the same in both.
struct RegionLight {
    Vec3 sum, squares;
    float change, change2;
    float count;
};
SORA_HD RegionLight no_region() {
    RegionLight r;
    r.sum = r.squares = vec3(0.0f);
    r.change = r.change2 = r.count = 0.0f;
    return r;
}
// Both in range.
SORA_HD RegionLight add_pixel(RegionLight r, Vec3 now, Vec3 before) {
    const float change = luminance(now) - luminance(before);
    r.sum = r.sum + now;
    r.squares = r.squares + now * now;
    r.change += change;
    r.change2 += change * change;
    r.count += 1.0f;
    return r;
}

}  // namespace sora

#endif
