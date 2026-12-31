// Reuse of the frames before in sequences of the path tracer: which old pixels show the surface of a new one, and for how
// many samples their light still counts. Definition: docs/RENDERING_CONTRACT.md section 4.2. A biased filter, unlike all else
// in that mode.
//
// Light is compared as range(), on a scale from 0 to 1, where the noise of a few samples is about as strong upwards as
// downwards. In linear light a clamp would cut off the rare bright paths but not the many dark ones, and the image would
// darken from frame to frame.
#ifndef SORA_SHARED_TEMPORAL_H
#define SORA_SHARED_TEMPORAL_H

#include "sora/shared/filter.h"
#include "sora/shared/wave_types.h"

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
// Likewise for what the denoiser is told, which does not depend on the light and so outlasts its changes.
struct GatheredGuides {
    SurfaceAov aov;
    float samples;
};
static_assert(sizeof(GatheredGuides) == 28, "GatheredGuides layout");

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

// Do two pixels show the same instance, or both of them none?
SORA_HD bool same_thing(u32 a, u32 b) { return same_instance(a, b) && (a == kNoSurface) == (b == kNoSurface); }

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

// Is the brightest of `count` pixels a dot that a rare bright path has left? Such a dot moves on as it is. A mean would make a
// spot of it, which the denoiser does not know for noise.
SORA_HD bool is_lone_dot(float brightest, float sum, float count, float exposure) {
    const float others = count - 1.0f;
    return brightest * others > 8.0f * (sum - brightest + others * 0.02f / exposure);
}

// How many frames the light of a surface may be remembered for, and what tells the denoiser about it.
SORA_CONSTANT float kReusedFrames = 4.0f;
// What is left of its samples each time it is taken from between pixels. That spreads the errors of a pixel over those next to
// it, where the denoiser no longer knows them for noise, and they would add up for as long as the camera moves.
SORA_CONSTANT float kResampled = 0.7f;

// Mirrors and glass show something that does not move along with them. Such a surface keeps its light only while the eye
// and the surface stay where they are, give or take what this many pixels are from the camera to the surface.
SORA_CONSTANT float kGlossyShift = 0.25f;
SORA_HD bool is_glossy(Material m) {
    // With the values of its textures at the point in question.
    return m.transmission > 0.0f || m.roughness < 0.4f || (m.clearcoat > 0.0f && m.clearcoat_roughness < 0.4f);
}
SORA_HD float glossy_memory(float shift) { return f_clamp(2.0f - shift / kGlossyShift, 0.0f, 1.0f); }

// Is what the denoiser is told about a pixel still what it was? From one for yes to zero for no. Materials may change.
SORA_HD float same_guides(SurfaceAov now, SurfaceAov before) {
    const Vec3 albedo = now.albedo - before.albedo, normal = now.normal - before.normal;
    return f_clamp(2.0f - 10.0f * f_sqrt(f_max(dot(albedo, albedo), 0.25f * dot(normal, normal))), 0.0f, 1.0f);
}

// Differences between the new light and the old over some pixels.
struct LightChange {
    float sum, squares, count;
};
SORA_HD LightChange no_change() {
    LightChange c;
    c.sum = c.squares = c.count = 0.0f;
    return c;
}
SORA_HD LightChange add_change(LightChange c, float difference) {
    c.sum += difference;
    c.squares += difference * difference;
    c.count += 1.0f;
    return c;
}
SORA_HD float mean_change(LightChange c) { return c.sum / c.count; }
SORA_HD float change_variance(LightChange c) {
    const float mean = mean_change(c);
    return f_max(c.squares / c.count - mean * mean, 0.0f);
}

// The light around a pixel, only of its own surface and where there is old light. The difference between new and old has no
// texture in it, as that is the same in both, so it tells changes of the light from noise much better than either does.
struct RegionLight {
    LightChange all, middle;  // 5 x 5 and 3 x 3 pixels
    LightChange corner[4];    // 3 x 3 pixels each, with the pixel itself in their corners
    float old_light, fourth;  // sums of the old light and of the fourth powers of all differences
};
SORA_HD RegionLight no_region() {
    RegionLight r;
    r.all = r.middle = r.corner[0] = r.corner[1] = r.corner[2] = r.corner[3] = no_change();
    r.old_light = r.fourth = 0.0f;
    return r;
}
// The pixel at (dx, dy) from the one in question, with the luminance of its old light and the new minus the old one.
SORA_HD RegionLight add_pixel(RegionLight r, int dx, int dy, float old_light, float difference) {
    r.old_light += old_light;
    r.all = add_change(r.all, difference);
    r.fourth += difference * difference * difference * difference;
    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) r.middle = add_change(r.middle, difference);
    for (int k = 0; k < 4; ++k)
        if (((k & 1) != 0 ? dx >= 0 : dx <= 0) && ((k & 2) != 0 ? dy >= 0 : dy <= 0))
            r.corner[k] = add_change(r.corner[k], difference);
    return r;
}

// For how many samples old light counts at most that is off by the square root of `excess2`, where the difference between
// two frames of `samples` each has the variance `noise`. The denoiser averages pixels, which removes noise but not that
// error, so it weighs more.
SORA_HD float worth_of_old_light(float excess2, float noise, float samples) {
    return excess2 > 0.0f ? samples * noise / (32.0f * excess2) : 1e9f;
}
// How many samples the old light of the pixel may count for, by how the light around it has changed.
SORA_HD float samples_after_change(RegionLight r, float samples, float exposure) {
    // In relation to the light that there is. Differences in what is shown as black do not matter.
    const float scale = 1.0f / (r.old_light / r.all.count + 0.02f / exposure), scale2 = scale * scale;
    const float tolerance2 = 1e-4f;
    const float noise = change_variance(r.all) * scale2, wide = mean_change(r.all) * scale;
    // Where less than three pixels make up the difference, and the rest cannot tell the mean to better than a third, a rare
    // bright path was found or not. To take each of them for a change would darken an image that lives on such paths.
    if (noise > 0.1f * r.all.count && r.all.squares * r.all.squares < 3.0f * r.fourth) return 1e9f;
    // A change of the whole region, by more than the standard error of its mean.
    const float limit = worth_of_old_light(wide * wide - noise / r.all.count - tolerance2, noise, samples);
    // And one of the pixel and those next to it, such as the edge of a shadow. That is noise in the variance above, but there
    // is a corner that it has not reached. The least of four variances is about half of the true one.
    float quiet = 1e30f;
    for (int k = 0; k < 4; ++k)
        if (r.corner[k].count > 3.0f)
            quiet = f_min(quiet, change_variance(r.corner[k]) * r.corner[k].count / (r.corner[k].count - 1.0f));
    quiet = quiet < 1e30f ? 2.0f * quiet * scale2 : noise;
    const float near = mean_change(r.middle) * scale;
    return f_min(limit, worth_of_old_light(near * near - 9.0f * quiet / r.middle.count - tolerance2, quiet, samples));
}
// The new light around a pixel, in range.
struct RegionRange {
    Vec3 sum, squares;
    float count;
};
SORA_HD RegionRange no_range() {
    RegionRange r;
    r.sum = r.squares = vec3(0.0f);
    r.count = 0.0f;
    return r;
}
SORA_HD RegionRange add_light(RegionRange r, Vec3 now, float exposure) {
    const Vec3 c = to_range(now, exposure);
    r.sum = r.sum + c;
    r.squares = r.squares + c * c;
    r.count += 1.0f;
    return r;
}
// The old light, no farther from the new light around it than that varies. A bias, as noise is not symmetrical: only for light
// that has changed.
SORA_HD Vec3 clamp_to_region(RegionRange r, Vec3 old_light, float exposure) {
    const Vec3 mean = r.sum / r.count, variance = r.squares / r.count - mean * mean;
    const Vec3 reach = vec3(f_sqrt(f_max(variance.x, 0.0f)), f_sqrt(f_max(variance.y, 0.0f)), f_sqrt(f_max(variance.z, 0.0f))) * 2.5f;
    const Vec3 c = to_range(old_light, exposure);
    const Vec3 kept = vec3(f_clamp(c.x, f_max(mean.x - reach.x, 0.0f), mean.x + reach.x),
                           f_clamp(c.y, f_max(mean.y - reach.y, 0.0f), mean.y + reach.y),
                           f_clamp(c.z, f_max(mean.z - reach.z, 0.0f), mean.z + reach.z));
    return kept == c ? old_light : from_range(kept, exposure);
}

}  // namespace sora

#endif
