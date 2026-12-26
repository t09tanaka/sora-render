// The fast mode, see section 8 of the rendering contract: the same estimates and the same filter as the kernels in
// src/hal/metal/fast_*.metal, where the reasons for them are given. Two things differ. Colours are in single precision,
// and any change of the scene but the camera starts a new sequence, so nothing has to look for changes of the light.
//
// Every launch covers the largest number of entries that a queue may have, and threads beyond its end return at once.
// That is cheaper than to wait for the count. Images do not depend on the order in which threads fill a queue.
#include "hal/cuda/cuda_backend.hpp"
#include "sora/shared/coverage.h"
#include "sora/shared/filter.h"
#include "sora/shared/restir.h"

namespace sora::hal::gpu {
namespace {

constexpr u32 kSeenFromFront = 0x80000000u, kAllTaps = 15u;
constexpr float kAnyTime = -1;

// Light samples and paths.
constexpr u32 kLightCandidates = 16, kExtraCandidates = 32, kBounceCandidates = 16;
constexpr float kLightShare = 32, kBounceLightShare = 16;  // light samples that one BRDF sample competes with
constexpr float kReservoirCap = 20, kSpatialRadiusMin = 6, kSpatialRadiusMax = 8;
constexpr u32 kSingleBounces = 3;  // with a launch of their own, before all others share one
constexpr u32 kUncutBounces = 6;   // the least max_bounces for which paths may end on light of the previous frame
constexpr float kCachedReach = 16, kUndisturbedSamples = 8;
constexpr float kLeastSurvival = 0.1f, kLeastTraced = 0.25f;  // of all paths, and of first rays from the diffuse lobe

// Samples and their history.
constexpr float kDiffuseMemory = 32, kBlurredLobe = 0.3f, kMaxLobe = 256;
constexpr float kGoodDiffuse = 0.001f, kGoodSpecular = 0.004f, kMaxExtraSamples = 4, kReflectionSamples = 3;
constexpr u32 kMostSlots = 1u << 22;  // of the regular samples, unless one for each pixel takes more
constexpr u32 kFirstFrameSamples = 64, kHiddenFirstSamples = 4, kRevealedSamples = 4;

// Filter.
constexpr u32 kWaveletPasses = 4;
constexpr float kColorEdge = 1.75f, kNormalPower = 64, kPlaneTolerance = 0.005f;

// Primary rays of pixels with an edge.
constexpr u32 kEdgeRays = 8, kMovingEdgeRays = 32, kOutlineRays = 64, kLightSteps = 16, kLightThreads = 65536;

// Decisions at the first hit are stratified over the screen, see sample_2d_screen().
constexpr u32 kDimShutter = 0, kDimLightPick = 1, kDimLightPoint = 2, kDimScatter = 3, kDimLobe = 4, kDimSurfaceTime = 5,
              kDimDither = 6, kDimCoverage = 7;
constexpr u32 kDimGoOn = 1024;  // beyond the four of every scattering event

enum Queue { Rays0, Rays1, Shadows, Extras, Edges, Queues };

struct Pass {
    u32 width, height, pixels, layers, max_bounces, light_count;
    u32 spp, total_spp;  // regular samples of one round and of the frame
    u32 seed, frame, first_sample;      // of this round
    u32 previous_sample, previous_layers;
    u32 capacity;                       // for extra samples
    u32 round;
    bool history, denoise, reuse, reservoirs, known_light, motion;
    float fresh_samples;
    float most_light;  // that a sample may bring
    Vec3 environment;
    CameraBasis camera, previous_camera;
    World world;
    Counters* counts;

    Vec3* film;
    SeenSurface* surfaces;
    const SeenSurface* previous_surfaces;
    Track* tracks;
    Reservoir* reservoir;
    const Reservoir* previous_reservoirs;
    PathSlot* slots;
    PathName* names;
    SlotRange* extra;
    PathRay* rays[2];
    ShadowRayItem* shadows;
    PixelLight *sums, *light;
    const PixelLight* previous_light;
    const Signals* previous_signals;
    Needs* needs;
    const Needs* previous_needs;
    Vec2* lobes;  // roughness, and the size of a reflection's own blur in pixels
    Noise* samples;
    u32 *marks, *edges, *queues;
};

// --- Small things -----------------------------------------------------------------------------------

__device__ u32 min_u32(u32 a, u32 b) { return a < b ? a : b; }

struct Int2 {
    int x, y;
};
__device__ Int2 place_of(const Pass& f, u32 pixel) { return {int(pixel % f.width), int(pixel / f.width)}; }
__device__ bool inside(const Pass& f, int x, int y) {
    return x >= 0 && y >= 0 && x < int(f.width) && y < int(f.height);
}
__device__ u32 parity_of(Int2 g) { return u32(g.x + g.y) & 1u; }
__device__ int round_down(float x) { return int(f_floor(x)); }

__device__ Sample2 screen_sample(const Pass& f, u32 pixel, ChainSample s, u32 dimension) {
    return sample_2d_chain(f.seed, pixel % f.width, pixel / f.width, s, f.spp, dimension);
}
__device__ Sample2 frame_sample(const Pass& f, u32 pixel, u32 dimension) {
    return sample_2d_screen(f.seed, morton_code(pixel % f.width, pixel / f.width), f.frame, dimension * 4);
}
__device__ Sample2 path_sample(u32 key, u32 dimension) {
    const UInt3 h = pcg3d(key, dimension, 0x2c1b3c6du);
    return {unit_float(h.x), unit_float(h.y)};
}
__device__ UInt3 path_key(const Pass& f, PathName n) {
    return pcg3d(n.pixel, n.sample.index << 1 | n.sample.chain, f.seed);
}

__device__ Material material_of(const Pass& f, const SeenSurface& s) {
    return f.world.materials[f.world.instances[s.instance & ~kSeenFromFront].material];
}
__device__ bool scatters(const Material& m) { return m.metallic > 0 || m.specular > 0 || !is_black(m.base_color); }
__device__ Vec3 emitted(const Material& m, bool front) { return front ? m.emission : vec3(0); }
__device__ bool is_light(const Pass& f, u32 instance) {
    return f.world.instances[instance & ~kSeenFromFront].first_light != kNoLight;
}
__device__ bool visible(const Pass& f, Vec3 origin, Vec3 direction, float distance, float t) {
    return closest(f.world, origin, direction, distance, t, true).instance == kNoHit;
}

// Does `other` show the same surface as `s`?
__device__ bool same_surface(const SeenSurface& s, const SeenSurface& other) {
    return other.depth > 0 && other.instance == s.instance &&
           on_same_plane(s.position, s.geometric, other.position, s.depth, 0.01f) &&
           dot(s.shading, other.shading) > 0.9f;
}

// The four pixels around a film position and their weights in a bilinear interpolation.
struct Footprint {
    int x0, y0;
    float fx, fy;
};
__device__ Footprint footprint(float x, float y) {
    const int x0 = round_down(x - 0.5f), y0 = round_down(y - 0.5f);
    return {x0, y0, x - 0.5f - float(x0), y - 0.5f - float(y0)};
}
__device__ float tap_weight(Footprint p, u32 k) { return (k & 1 ? p.fx : 1 - p.fx) * (k >> 1 ? p.fy : 1 - p.fy); }
__device__ u32 tap(const Pass& f, Footprint p, u32 k) {
    return u32(p.y0 + int(k >> 1)) * f.width + u32(p.x0 + int(k & 1));
}
// Those of them that show the surface `s`, one bit each.
__device__ u32 matching_taps(const Pass& f, FilmPoint film, const SeenSurface& s) {
    // Far outside of the image a float has no meaning as a pixel.
    if (!(film.depth > 0 && film.x > -1 && film.y > -1 && film.x < f.width + 1.0f && film.y < f.height + 1.0f)) return 0;
    const Footprint p = footprint(film.x, film.y);
    u32 taps = 0;
    float total = 0;
    for (u32 k = 0; k < 4; ++k) {
        if (!inside(f, p.x0 + int(k & 1), p.y0 + int(k >> 1))) continue;
        if (!same_surface(s, f.previous_surfaces[tap(f, p, k)])) continue;
        taps |= 1u << k;
        total += tap_weight(p, k);
    }
    return total > 1e-3f ? taps : 0;
}
// The one with the largest weight among `taps`, which are not empty.
__device__ u32 nearest_tap(const Pass& f, float x, float y, u32 taps) {
    const Footprint p = footprint(x, y);
    float best = -1;
    u32 pixel = 0;
    for (u32 k = 0; k < 4; ++k) {
        if (!(taps & 1u << k) || tap_weight(p, k) <= best) continue;
        best = tap_weight(p, k);
        pixel = tap(f, p, k);
    }
    return pixel;
}

// --- First hits ---------------------------------------------------------------------------------------

__device__ SeenSurface seen_surface(const Pass& f, HitItem h, Vec3 direction, float t) {
    const Surface s = surface(f.world, h, -direction, t);
    const auto& m = f.world.instances[h.instance].transform;
    return {dot(s.position - f.camera.position, f.camera.forward), h.instance | (s.normals.front ? kSeenFromFront : 0u),
            m.open == m.close ? kAnyTime : t, s.position, s.normals.geometric, s.normals.shading};
}

__global__ void primary(Pass f, u32 rounds) {
    const u32 i = index();
    if (i >= f.pixels) return;
    if (!i) {
        for (u32 q = 0; q < Queues; ++q) f.queues[q] = 0;
        atomicAdd(&f.counts->paths, static_cast<unsigned long long>(f.pixels));
        atomicAdd(&f.counts->samples, static_cast<unsigned long long>(f.pixels) * f.spp * rounds);
    }
    f.film[i] = vec3(0);
    f.marks[i] = f.edges[i] = 0;
    const Vec3 d = camera_direction(f.camera, i % f.width + 0.5f, i / f.width + 0.5f, f.width, f.height);
    const float t = frame_sample(f, i, kDimSurfaceTime).x;
    const HitItem h = closest(f.world, f.camera.position, d, 1e30f, t);
    SeenSurface s{};
    s.instance = kNoHit;
    Track track{0, 0, float(f.total_spp), 0};
    if (h.instance != kNoHit) {
        s = seen_surface(f, h, d, t);
        if (f.history) {
            const FilmPoint film = camera_project(f.previous_camera, s.position, f.width, f.height);
            track.taps = matching_taps(f, film, s);
            track.x = film.x;
            track.y = film.y;
        }
        if (f.denoise) {
            track.wanted = track.taps ? f.previous_needs[nearest_tap(f, track.x, track.y, track.taps)].samples
                                      : f.fresh_samples;
            if (!scatters(material_of(f, s))) track.wanted = 0;
        }
    }
    f.surfaces[i] = s;
    f.tracks[i] = track;
    // In 1/256 of a sample.
    if (f.history && track.wanted > f.total_spp)
        atomicAdd(&f.counts->wanted, static_cast<unsigned long long>((track.wanted - f.total_spp) * 256));
}

// Reserves slots for the samples of pixels to which the regular ones are not enough. They are a part of the first round.
__global__ void top_up(Pass f) {
    const u32 i = index();
    if (i >= f.pixels) return;
    float wanted = f_max(f.tracks[i].wanted - float(f.total_spp), 0);
    // If the pixels ask for more than fits, all of them get a smaller share.
    wanted *= f_min(0.95f * float(f.capacity) / f_max(float(f.counts->wanted) / 256, 1), 1);
    // Fractions of a sample are dithered, or a small demand would never be met.
    const u32 count = u32(f_min(wanted + frame_sample(f, i, kDimDither).x, kMaxExtraSamples));
    f.extra[i] = {0, 0};
    if (!count) return;
    const u32 first = atomicAdd(f.queues + Extras, count);
    if (first + count > f.capacity) {
        // The names of these slots are read, but no pixel looks at them.
        for (u32 k = first; k < f.capacity; ++k) f.names[k] = {kNoHit, {0, 0}};
        return;
    }
    f.extra[i] = {f.pixels * f.spp + first, count};
    for (u32 k = 0; k < count; ++k)
        f.names[first + k] = {i, extra_sample(f.frame, f.first_sample + f.total_spp, k, parity_of(place_of(f, i)))};
    atomicAdd(&f.counts->samples, static_cast<unsigned long long>(count));
}

__device__ PathName path_name(const Pass& f, u32 slot) {
    if (slot >= f.pixels * f.spp) return f.names[slot - f.pixels * f.spp];
    const u32 pixel = slot / f.spp;
    return {pixel, regular_sample(f.first_sample + slot % f.spp, parity_of(place_of(f, pixel)))};
}
// Time of all rays of a path. On a surface that stands still every sample has its own.
__device__ float path_time(const Pass& f, PathName n) {
    const float t = f.surfaces[n.pixel].time;
    return t == kAnyTime ? screen_sample(f, n.pixel, n.sample, kDimShutter).x : t;
}

// --- Direct light -------------------------------------------------------------------------------------

// Resampled importance sampling: draws candidates by power and keeps one with probability proportional to its
// unshadowed contribution.
__device__ Reservoir choose_light(const Pass& f, const ShadingPoint& x, u32 count, float share, Sample2 pick,
                                  Sample2 point, float t) {
    Reservoir best = empty_reservoir();
    best.count = count;
    if (!f.light_count) return best;
    Selection s = begin_selection(pick.y);
    const TargetPoint at = target_point(x);
    for (u32 i = 0; i < count; ++i) {
        const float u = (i + pick.x) / count;
        u32 lo = 0, hi = f.light_count - 1;
        while (lo < hi) {
            const u32 mid = lo + (hi - lo) / 2;
            if (u < f.world.lights[mid].cdf) hi = mid;
            else lo = mid + 1;
        }
        const LightTriangle l = light_at(f.world, lo, t);
        const Sample2 b = sample_triangle(rotate_r2(point, i));
        const float target = light_target(at, l, b.x, b.y, share);
        s = select(s, target / (l.pick_pdf * count));
        if (!s.taken) continue;
        best.light = lo;
        best.b1 = b.x;
        best.b2 = b.y;
        best.target = target;
    }
    best.weight = contribution_weight(s.sum, best.target);
    return best;
}

__device__ ShadingPoint seen_point(CameraBasis camera, const SeenSurface& s, const Material& m) {
    return shading_point(s.position, s.geometric, s.shading, normalize(camera.position - s.position), m);
}

// A reservoir of `chain` in the previous frame that this surface may go on with, kNoHit if there is none. It is that of
// a pixel in a ring around the same surface point, so that samples spread over the surface as well.
__device__ u32 previous_reservoir(const Pass& f, const Track& track, u32 chain, Sample2 u) {
    if (!f.reuse || !track.taps) return kNoHit;
    const Footprint p = footprint(track.x, track.y);
    float best = -1;
    u32 place = kNoHit, best_layer = 0;
    for (u32 k = 0; k < 4; ++k) {
        if (!(track.taps & 1u << k)) continue;
        const u32 q = tap(f, p, k), layer = (chain + f.previous_sample + parity_of(place_of(f, q))) & 1u;
        if (layer >= f.previous_layers || tap_weight(p, k) <= best) continue;
        best = tap_weight(p, k);
        place = q;
        best_layer = layer;
    }
    if (place == kNoHit) return kNoHit;
    const float radius = f_lerp(kSpatialRadiusMin, kSpatialRadiusMax, u.x), angle = 2 * kPi * u.y;
    const Int2 at = place_of(f, place);
    int x = at.x + round_down(radius * f_cos(angle) + 0.5f);
    const int y = at.y + round_down(radius * f_sin(angle) + 0.5f);
    x ^= (x + y + at.x + at.y) & 1;  // the same colour of the checkerboard
    if (inside(f, x, y)) {
        const u32 other = u32(y) * f.width + u32(x);
        if (same_surface(f.previous_surfaces[place], f.previous_surfaces[other])) place = other;
    }
    return best_layer * f.pixels + place;
}

// Fresh candidates, merged with what the same surface kept from the previous frame.
__global__ void reservoirs(Pass f) {
    const u32 i = index();
    if (i >= f.pixels) return;
    const SeenSurface s = f.surfaces[i];
    // Nothing has been looked for where nothing is reflected, so the count is zero there.
    if (s.depth <= 0 || !scatters(material_of(f, s))) {
        for (u32 layer = 0; layer < f.layers; ++layer) f.reservoir[layer * f.pixels + i] = empty_reservoir();
        return;
    }
    const Material m = material_of(f, s);
    const ShadingPoint x = seen_point(f.camera, s, m);
    for (u32 layer = 0; layer < f.layers; ++layer) {
        const PathName name{i, regular_sample(f.first_sample + layer, parity_of(place_of(f, i)))};
        const float t = path_time(f, name);
        Reservoir kept = choose_light(f, x, kLightCandidates, kLightShare, screen_sample(f, i, name.sample, kDimLightPick),
                                      screen_sample(f, i, name.sample, kDimLightPoint), t);
        const u32 key = path_key(f, name).z;
        const u32 place = previous_reservoir(f, f.tracks[i], name.sample.chain, path_sample(key, 1));
        const Reservoir before = place == kNoHit ? empty_reservoir() : f.previous_reservoirs[place];
        const float count = f_min(before.count, kReservoirCap);
        if (count > 0) {
            // Visibility is never a part of a weight: a light hidden from here may light the pixel that goes on with it.
            const TargetPoint there = target_point(seen_point(f.previous_camera, f.previous_surfaces[place % f.pixels], m));
            const float candidates = kept.count;
            float mine = 0, theirs = 0, target = 0;
            if (kept.light != kNoLight) {
                const float other = light_target(there, light_at(f.world, kept.light, t), kept.b1, kept.b2, kLightShare);
                mine = mis_balance(candidates * kept.target, count * other) * kept.target * kept.weight;
            }
            if (before.light != kNoLight) {
                const LightTriangle l = light_at(f.world, before.light, t);
                target = light_target(target_point(x), l, before.b1, before.b2, kLightShare);
                const float other = light_target(there, l, before.b1, before.b2, kLightShare);
                theirs = mis_balance(count * other, candidates * target) * target * before.weight;
            }
            const Selection choice = select(select(begin_selection(path_sample(key, 0).x), mine), theirs);
            if (choice.taken) kept = {before.light, before.b1, before.b2, 0, target, 0};
            kept.weight = contribution_weight(choice.sum, kept.target);
            kept.count = candidates + count;
        }
        f.reservoir[layer * f.pixels + i] = kept;
    }
}

// --- Paths ----------------------------------------------------------------------------------------------

// Starts a path: direct light, and the first scattered ray. One that goes to the diffuse lobe is only taken with a
// probability that is smaller where the history needs no news. The density which weighs it against light samples stays
// that of all rays.
__global__ void start_paths(Pass f) {
    const u32 i = index(), regular = f.pixels * f.spp;
    if (i >= regular + (f.history && !f.round ? min_u32(f.queues[Extras], f.capacity) : 0u)) return;
    PathSlot& slot = f.slots[i];
    slot = {};
    const PathName name = path_name(f, i);
    if (name.pixel == kNoHit) return;
    const SeenSurface s = f.surfaces[name.pixel];
    if (s.depth <= 0 || !f.max_bounces) return;
    const Material m = material_of(f, s);
    if (!scatters(m)) return;
    const ShadingPoint x = seen_point(f.camera, s, m);
    const float t = path_time(f, name);
    if (f.light_count) {
        const bool kept = f.reservoirs && !f.round && i < regular && i % f.spp < f.layers;
        const Reservoir c = kept ? f.reservoir[i % f.spp * f.pixels + name.pixel]
                                 : choose_light(f, x, kExtraCandidates, kLightShare,
                                                screen_sample(f, name.pixel, name.sample, kDimLightPick),
                                                screen_sample(f, name.pixel, name.sample, kDimLightPoint), t);
        if (c.light != kNoLight) {
            const LightTriangle l = light_at(f.world, c.light, t);
            const LightContribution value = light_contribution(x, l, c.b1, c.b2, kLightShare);
            if (value.target > 0) {
                slot.diffuse = l.emission * (value.diffuse * c.weight);
                slot.specular = value.specular * l.emission * c.weight;
                f.shadows[atomicAdd(f.queues + Shadows, 1u)] = {x.origin, value.distance, value.direction, t, vec3(0), i};
            }
        }
    }
    const float survival = i < regular ? f_clamp(f.tracks[name.pixel].wanted / f.total_spp, kLeastTraced, 1) : 1;
    const Sample2 lobe = screen_sample(f, name.pixel, name.sample, kDimLobe);
    if ((lobe.x >= x.brdf.p_spec && lobe.y >= survival) || x.brdf.wo.z <= 0) return;
    const Vec3 wi = sample_direction(x.brdf, lobe.x, screen_sample(f, name.pixel, name.sample, kDimScatter));
    const Vec3 direction = to_world(x.basis, wi);
    if (!(wi.z > 0 && dot(x.normal, direction) > 0)) return;
    const BrdfTerms terms = eval_brdf_terms(m, x.brdf, wi);
    if (!(terms.pdf > 0)) return;
    const float scale = wi.z / thinned_pdf(x.brdf, terms.pdf, wi.z, survival);
    slot.diffuse_weight = terms.diffuse * scale;
    slot.specular_weight = terms.specular * scale;
    f.rays[0][atomicAdd(f.queues + Rays0, 1u)] = {x.origin, direction, vec3(1), terms.pdf, i};
}

// Shadow rays. `direct` ones belong to first hits, whose light is in its slot already and goes out if it is hidden.
// No two of a launch have the same slot.
__global__ void shadow(Pass f, bool direct) {
    const u32 i = index(), count = f.queues[Shadows];
    if (!i) atomicAdd(&f.counts->shadows, static_cast<unsigned long long>(count));
    if (i >= count) return;
    const ShadowRayItem r = f.shadows[i];
    if (r.shutter_t != path_time(f, path_name(f, r.path_id))) atomicAdd(&f.counts->mismatch, 1ull);
    const bool lit = visible(f, r.origin, r.direction, r.t_max, r.shutter_t);
    PathSlot& slot = f.slots[r.path_id];
    if (direct && !lit) slot.diffuse = slot.specular = vec3(0);
    if (!direct && lit) slot.arrived = slot.arrived + r.radiance;
}

// Between launches that fill a queue and those that empty it.
__global__ void clear_queues(Pass f, u32 first, u32 second) {
    if (!index()) f.queues[first] = f.queues[second] = 0;
}

// Diffuse light that the previous frame shows at a surface point, if it shows the point at all, without the part of the
// BRDF that turns with the view. Not if the ray was short, except in a mirror: in the corner between two surfaces the
// error of the filter would feed itself.
__device__ bool cached_light(const Pass& f, const Surface& s, HitItem h, bool mirrored, Vec3& light) {
    if (!f.known_light) return false;
    const FilmPoint film = camera_project(f.previous_camera, s.position, f.width, f.height);
    if (!(film.depth > 0 && film.x >= 0 && film.y >= 0 && film.x < f.width && film.y < f.height)) return false;
    const float pixel_size = film.depth * 2 * length(f.previous_camera.up) / f.height;
    if (!mirrored && h.distance < kCachedReach * pixel_size) return false;
    const u32 pixel = u32(film.y) * f.width + u32(film.x);
    const ChainPair& known = f.previous_light[pixel].diffuse;
    if (known.count_a + known.count_b < kUndisturbedSamples) return false;
    const SeenSurface seen{film.depth, h.instance | (s.normals.front ? kSeenFromFront : 0u), 0, s.position,
                           s.normals.geometric, s.normals.shading};
    if (!same_surface(seen, f.previous_surfaces[pixel])) return false;
    light = f.previous_signals[pixel].diffuse.color;
    return true;
}

// One scattering event at the end of a ray: returns the light that the surface itself sends back, chooses one light
// sample, and replaces the ray by the scattered one. `alive` tells whether there is one, a sample is valid if it is not
// black.
__device__ Vec3 scatter_once(const Pass& f, HitItem h, u32 depth, bool mirrored, u32 key, float t, PathRay& ray,
                             ShadowRayItem& sample, bool& alive) {
    alive = false;
    sample.radiance = vec3(0);
    if (h.instance == kNoHit) return ray.throughput * f.environment;
    const Vec3 wo = -ray.direction;
    const Surface s = surface(f.world, h, wo, t);
    const auto& in = f.world.instances[h.instance];
    const Material m = f.world.materials[in.material];
    Vec3 light = vec3(0);
    if (s.normals.front && in.first_light != kNoLight) {
        const float pick = f.world.lights[in.first_light + h.primitive].pick_pdf;
        const float pdf = area_to_solid_angle(pick * 2 / s.double_area, h.distance * h.distance,
                                              dot(s.normals.geometric, wo));
        light = ray.throughput * m.emission *
                light_share_of_brdf(ray.pdf, pdf, depth == 1 ? kLightShare : kBounceLightShare);
    }
    // What the previous frame knows covers the diffuse part. The path goes on for the sake of the reflection alone,
    // and as rarely as that is weak.
    Vec3 known;
    float share = 1;
    bool reflection_only = false;
    if (m.metallic < 1 && !is_black(m.base_color) && cached_light(f, s, h, mirrored, known)) {
        const float cos_o = dot(s.normals.shading, wo);
        light = light + ray.throughput * m.base_color * known * diffuse_transmission(m, cos_o);
        reflection_only = true;
        share = m.metallic <= 0 && m.specular <= 0
                    ? 0
                    : f_clamp(max_component(ray.throughput * specular_albedo(m, cos_o)), kLeastSurvival, 1);
    }
    if (depth >= f.max_bounces || !scatters(m) || path_sample(key, kDimGoOn + depth).x >= share) return light;
    ShadingPoint x = shading_point(s.position, s.normals.geometric, s.normals.shading, wo, m);
    if (reflection_only) {
        x.brdf.diffuse = 0;
        x.brdf.p_spec = 1;
    }
    const u32 dim = depth * 4;
    if (f.light_count) {
        const Reservoir c = choose_light(f, x, kBounceCandidates, kBounceLightShare, path_sample(key, dim),
                                         path_sample(key, dim + 1), t);
        if (c.light != kNoLight) {
            const LightTriangle l = light_at(f.world, c.light, t);
            const LightContribution value = light_contribution(x, l, c.b1, c.b2, kBounceLightShare);
            if (value.target > 0)
                sample = {x.origin, value.distance, value.direction, t,
                          ray.throughput * (m.base_color * value.diffuse + value.specular) * l.emission *
                              (c.weight / share),
                          ray.slot};
        }
    }
    const Sample2 lobe = path_sample(key, dim + 2);
    const Vec3 wi = sample_direction(x.brdf, lobe.x, path_sample(key, dim + 3)), direction = to_world(x.basis, wi);
    if (!(x.brdf.wo.z > 0 && wi.z > 0 && dot(x.normal, direction) > 0)) return light;
    const BrdfTerms terms = eval_brdf_terms(m, x.brdf, wi);
    if (!(terms.pdf > 0)) return light;
    const Vec3 carried =
        ray.throughput * (m.base_color * terms.diffuse + terms.specular) * (wi.z / (terms.pdf * share));
    const float survival = f_clamp(max_component(carried), kLeastSurvival, 1);
    if (is_black(carried) || lobe.y >= survival) return light;
    ray = {x.origin, direction, carried / survival, terms.pdf, ray.slot};
    alive = true;
    return light;
}

// One scattering event of all paths.
__global__ void bounce(Pass f, u32 depth) {
    const u32 i = index(), in = (depth - 1) & 1u, count = f.queues[in];
    if (!i) atomicAdd(&f.counts->paths, static_cast<unsigned long long>(count));
    if (i >= count) return;
    PathRay ray = f.rays[in][i];
    PathSlot& slot = f.slots[ray.slot];
    const PathName name = path_name(f, ray.slot);
    const float t = path_time(f, name);
    const HitItem h = closest(f.world, ray.origin, ray.direction, 1e30f, t);
    if (depth == 1 && h.instance != kNoHit) slot.nearness = nearness(f.surfaces[name.pixel].depth, h.distance);
    ShadowRayItem sample;
    bool alive;
    slot.arrived = slot.arrived + scatter_once(f, h, depth, depth == 1 && slot.diffuse_weight == 0, path_key(f, name).y, t,
                                               ray, sample, alive);
    if (!is_black(sample.radiance)) f.shadows[atomicAdd(f.queues + Shadows, 1u)] = sample;
    if (alive) f.rays[in ^ 1u][atomicAdd(f.queues + (in ^ 1u), 1u)] = ray;
}

// All that is left of the paths. Few get this far.
__global__ void finish_paths(Pass f, u32 depth) {
    const u32 i = index(), in = (depth - 1) & 1u;
    if (i >= f.queues[in]) return;
    PathRay ray = f.rays[in][i];
    const PathName name = path_name(f, ray.slot);
    const float t = path_time(f, name);
    const u32 key = path_key(f, name).y;
    Vec3 sum = vec3(0);
    unsigned long long paths = 0, shadows = 0;
    for (bool alive = true; alive; ++depth) {
        const HitItem h = closest(f.world, ray.origin, ray.direction, 1e30f, t);
        ++paths;
        ShadowRayItem sample;
        sum = sum + scatter_once(f, h, depth, false, key, t, ray, sample, alive);
        if (is_black(sample.radiance)) continue;
        ++shadows;
        if (visible(f, sample.origin, sample.direction, sample.t_max, t)) sum = sum + sample.radiance;
    }
    PathSlot& slot = f.slots[ray.slot];
    slot.arrived = slot.arrived + sum;
    atomicAdd(&f.counts->paths, paths);
    if (shadows) atomicAdd(&f.counts->shadows, shadows);
}

// --- Sums over the samples of a frame -------------------------------------------------------------------

__device__ Vec3 at_most(Vec3 c, float limit) {
    return vec3(f_min(c.x, limit), f_min(c.y, limit), f_min(c.z, limit));
}
__device__ void add_sample(ChainPair& to, u32 chain, Vec3 c) {
    Vec3& sum = chain ? to.b : to.a;
    sum = sum + c;
    (chain ? to.count_b : to.count_a) += 1;
}
// The samples that a pixel has got in this frame up to this round, as sums.
__device__ PixelLight fresh_light(const Pass& f, u32 pixel) {
    PixelLight out{};
    if (f.round) out = f.sums[pixel];
    const SlotRange extra = f.history && !f.round ? f.extra[pixel] : SlotRange{0, 0};
    for (u32 k = 0; k < f.spp + extra.count; ++k) {
        const u32 at = k < f.spp ? pixel * f.spp + k : extra.first + (k - f.spp);
        const PathSlot& s = f.slots[at];
        const Vec3 d = s.diffuse + s.arrived * s.diffuse_weight, c = s.specular + s.arrived * s.specular_weight;
        if (!valid(d + c, f.counts)) continue;
        const u32 chain = path_name(f, at).sample.chain;
        add_sample(out.diffuse, chain, at_most(d, f.most_light));
        add_sample(out.specular, chain, at_most(c, f.most_light));
        // What is close moves the most and shows first where it is wrong, so it counts for more.
        const float n = s.nearness, weight = luminance(s.specular_weight) * n * n * n;
        out.near += weight * n;
        out.near_weight += weight;
    }
    return out;
}
__global__ void collect(Pass f) {
    const u32 i = index();
    if (i < f.pixels) f.sums[i] = fresh_light(f, i);
}

// --- Temporal accumulation -------------------------------------------------------------------------------

// Weights of a cubic spline through four points, for a place between the second and the third (Catmull & Rom 1974).
__device__ float spline(float t, int k) {
    const float t2 = t * t, t3 = t2 * t;
    return 0.5f * (k == 0 ? 2 * t2 - t3 - t : k == 1 ? 3 * t3 - 5 * t2 + 2 : k == 2 ? 4 * t2 - 3 * t3 + t : t3 - t2);
}

// The history of one signal at a place of the previous frame. Where all pixels around show one surface, and `sharp`
// tells that the light has details to lose, it is interpolated by a spline: a bilinear one would blur it a little more
// in every frame.
__device__ ChainPair fetch_history(const Pass& f, float x, float y, u32 taps, ChainPair PixelLight::*signal, bool sharp) {
    const Footprint p = footprint(x, y);
    ChainPair out{};
    float total = 0, total_a = 0, total_b = 0;
    bool smooth = sharp && taps == kAllTaps && p.x0 > 0 && p.y0 > 0 && p.x0 + 2 < int(f.width) && p.y0 + 2 < int(f.height);
    for (u32 k = 0; k < 4; ++k) {
        if (!(taps & 1u << k)) continue;
        const u32 q = tap(f, p, k);
        const ChainPair& h = f.previous_light[q].*signal;
        const float w = tap_weight(p, k);
        out.count_a += h.count_a * w;
        out.count_b += h.count_b * w;
        total += w;
        if (h.count_a > 0) {
            out.a = out.a + h.a * w;
            total_a += w;
        }
        if (h.count_b > 0) {
            out.b = out.b + h.b * w;
            total_b += w;
        }
        smooth = smooth && f.previous_needs[q].one_surface;
    }
    if (total <= 0) return ChainPair{};
    out.count_a /= total;
    out.count_b /= total;
    out.a = out.a / f_max(total_a, 1e-6f);
    out.b = out.b / f_max(total_b, 1e-6f);
    if (!smooth) return out;
    Vec3 a = vec3(0), b = vec3(0);
    float weights = 0;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
            if ((i == 0 || i == 3) && (j == 0 || j == 3)) continue;  // next to nothing
            const ChainPair& h = f.previous_light[u32(p.y0 + j - 1) * f.width + u32(p.x0 + i - 1)].*signal;
            if (h.count_a <= 0 || h.count_b <= 0) return out;
            const float w = spline(p.fx, i) * spline(p.fy, j);
            a = a + h.a * w;
            b = b + h.b * w;
            weights += w;
        }
    a = a / weights;
    b = b / weights;
    out.a = vec3(f_max(a.x, 0), f_max(a.y, 0), f_max(a.z, 0));
    out.b = vec3(f_max(b.x, 0), f_max(b.y, 0), f_max(b.z, 0));
    return out;
}

// Adds the sums of this frame, times `scale`, to a mean that stands for at most `cap` samples per chain.
__device__ ChainPair blend(const ChainPair& history, const ChainPair& sums, Vec3 scale, float cap) {
    const float na = f_min(history.count_a, cap), nb = f_min(history.count_b, cap);
    ChainPair r;
    r.count_a = na + sums.count_a;
    r.count_b = nb + sums.count_b;
    r.a = r.count_a > 0 ? (history.a * na + sums.a * scale) / r.count_a : vec3(0);
    r.b = r.count_b > 0 ? (history.b * nb + sums.b * scale) / r.count_b : vec3(0);
    return r;
}
__device__ float samples_of(const ChainPair& c) { return c.count_a + c.count_b; }
__device__ float share_of_a(const ChainPair& c) { return samples_of(c) > 0 ? c.count_a / samples_of(c) : 0.5f; }
__device__ Signal mean_of(const ChainPair& c) {
    return {lerp(c.b, c.a, share_of_a(c)),
            c.count_a > 0 && c.count_b > 0 ? 0.5f * (luminance(c.a) - luminance(c.b)) : 0};
}
// Root of the variance of that mean, estimated from one difference between the chains. Negative if there is only one.
__device__ float deviation_of(const ChainPair& c) {
    if (c.count_a <= 0 || c.count_b <= 0) return -1;
    const float share = share_of_a(c);
    return f_max(share, 1 - share) * length(c.a - c.b);
}

// Mean curvature of the surface around a pixel, from the normals of its direct neighbours.
__device__ float curvature_at(const Pass& f, Int2 g, const SeenSurface& s) {
    float sum = 0, count = 0;
    for (int k = 0; k < 4; ++k) {
        const int x = g.x + (k == 0) - (k == 1), y = g.y + (k == 2) - (k == 3);
        if (!inside(f, x, y)) continue;
        const SeenSurface& other = f.surfaces[u32(y) * f.width + u32(x)];
        if (other.instance != s.instance) continue;
        const Vec3 dn = other.shading - s.shading, dx = other.position - s.position;
        const float d2 = dot(dx, dx);
        if (dot(dn, dn) > 0.1f || d2 <= 0) continue;  // a crease is not curvature
        sum += dot(dn, dx) / d2;
        count += 1;
    }
    return count > 0 ? sum / count : 0;
}

__global__ void temporal(Pass f, Signals* signals, Noise* noise) {
    const u32 i = index();
    if (i >= f.pixels) return;
    const SeenSurface s = f.surfaces[i];
    PixelLight out{};
    float roughness = 1, lobe = kMaxLobe;
    if (s.depth > 0) {
        const Material m = material_of(f, s);
        roughness = m.roughness;
        const Int2 g = place_of(f, i);
        const Vec3 at = s.position - f.camera.position, to_eye = normalize(-at);
        const float cos_o = dot(s.shading, to_eye), view = length(at);
        const PixelLight now = fresh_light(f, i);
        const bool glossy = m.metallic > 0 || m.specular > 0;
        const Track track = f.tracks[i];
        const bool accumulate = f.denoise && f.history;
        ChainPair diffuse{}, specular{};
        float near = now.near, near_weight = now.near_weight, same_reflection = 1;
        if (accumulate && track.taps) {
            diffuse = fetch_history(f, track.x, track.y, track.taps, &PixelLight::diffuse, true);
            // What the surface reflects, over a small window: single samples are too noisy. A pixel and those around it
            // pass on what they know. In sum they forget half of it.
            const u32 centre = nearest_tap(f, track.x, track.y, track.taps);
            const Int2 c = place_of(f, centre);
            for (int k = 0; glossy && k < 9; ++k) {
                const int x = c.x + k % 3 - 1, y = c.y + k / 3 - 1;
                if (!inside(f, x, y)) continue;
                const u32 q = u32(y) * f.width + u32(x);
                if (f.previous_surfaces[q].instance != s.instance) continue;
                near += f.previous_light[q].near * (0.5f / 9);
                near_weight += f.previous_light[q].near_weight * (0.5f / 9);
            }
        }
        if (near_weight > 0) {
            const float cosine = f_max(cos_o, 0.05f), nearest = near / near_weight;
            const MirrorBend bend =
                mirror_bend(view, distance_from_nearness(s.depth, nearest), curvature_at(f, g, s), cosine);
            // Pixels by which a lobe of half-width 2 alpha blurs what it reflects.
            lobe = 2 * ggx_alpha(roughness) * cosine * cosine / (view * bend.along) * f.height / length(f.camera.up);
            if (accumulate) {
                // A reflection sticks to its mirror image, not to the surface it is seen in.
                const Vec3 there = s.position + reflection_shift(s.shading, to_eye, view, bend,
                                                                 f.previous_camera.position - f.camera.position);
                const FilmPoint film = camera_project(f.previous_camera, there, f.width, f.height);
                const u32 taps = matching_taps(f, film, s);
                if (taps) {
                    specular = fetch_history(f, film.x, film.y, taps, &PixelLight::specular, roughness < kBlurredLobe);
                    // Its motion is only known for what is reflected now, which is not what was reflected there before
                    // if the two are at different distances.
                    const PixelLight& was = f.previous_light[nearest_tap(f, film.x, film.y, taps)];
                    if (was.near_weight > 0) same_reflection = same_distance(nearest, was.near / was.near_weight);
                }
            }
        }
        const Vec3 albedo = specular_albedo(m, cos_o);
        out.diffuse = blend(diffuse, now.diffuse, vec3(1 / diffuse_transmission(m, cos_o)), kDiffuseMemory);
        if (glossy)
            out.specular = blend(specular, now.specular, vec3(1 / albedo.x, 1 / albedo.y, 1 / albedo.z),
                                 specular_memory(roughness) * same_reflection);
        out.near = near;
        out.near_weight = near_weight;
    }
    f.light[i] = out;
    f.lobes[i] = {roughness, f_min(lobe, kMaxLobe)};
    signals[i] = {mean_of(out.diffuse), mean_of(out.specular)};
    noise[i] = {deviation_of(out.diffuse), deviation_of(out.specular)};
}

// --- Spatial filter ----------------------------------------------------------------------------------------

__device__ bool same_side(const SeenSurface& a, const SeenSurface& b) { return b.depth > 0 && a.instance == b.instance; }
__device__ float plane_distance(const SeenSurface& s, const SeenSurface& other) {
    return f_abs(dot(s.geometric, other.position - s.position)) / (kPlaneTolerance * s.depth);
}

// What the variance kernel sums up for each signal.
struct Pool {
    float variance = 0, pairs = 0, samples = 0, own = 0;
    Vec3 color = vec3(0);
    float split = 0;
    Smallest3 gaps = no_values();
};
__device__ void add_to_pool(Pool& p, const Signal& centre, const Signal& s, const ChainPair& c, float noise, float w,
                            bool ring) {
    const float count = samples_of(c);
    if (noise >= 0) {  // the variance of one sample, from the pixels that have both chains
        p.variance += w * count * noise * noise;
        p.pairs += w;
    }
    p.samples += w * count;
    p.color = p.color + s.color * (w * count);
    p.split += s.split * (w * count);
    if (!ring || w < 0.1f) return;
    const Vec3 d = centre.color - s.color;
    p.gaps = add_value(p.gaps, luminance(d) > 0 ? dot(d, d) : 0);
}
__device__ void finish_pool(const Pool& p, float total, Signal& s, float& deviation, float& samples) {
    const float lack = f_max(0.5f * p.samples / total - p.own, 0);
    samples = f_max(p.own + lack, 0.5f);
    const float borrowed = lack / samples;
    float variance = p.pairs > 0 ? p.variance / p.pairs / samples : 0;
    if (p.gaps.third < 1e30f) variance = f_max(variance, p.gaps.third * (1 - borrowed) * (1 - borrowed));
    deviation = f_sqrt(variance);
    if (p.samples > 0)
        s = {lerp(s.color, p.color / p.samples, borrowed), f_lerp(s.split, p.split / p.samples, borrowed)};
}

// Noise of every pixel, from the differences between the chains around it. Both may agree on a wrong colour, so a pixel
// that is brighter than all but two of its neighbours gets the distance to them. One that stands for less than half as
// many samples as those around it takes what it lacks from them.
__global__ void variance(Pass f, const Signals* source, const Noise* noise, Signals* filtered, Noise* deviations) {
    const u32 i = index();
    if (i >= f.pixels) return;
    const SeenSurface s = f.surfaces[i];
    Signals out = source[i];
    Noise deviation{0, 0}, samples{1, 1};
    if (s.depth > 0) {
        const Signals centre = out;
        const Int2 g = place_of(f, i);
        Pool diffuse, specular;
        diffuse.own = samples_of(f.light[i].diffuse);
        specular.own = samples_of(f.light[i].specular);
        float total = 0;
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const int off = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
                if (off > 2 || !inside(f, g.x + dx, g.y + dy)) continue;
                const u32 q = u32(g.y + dy) * f.width + u32(g.x + dx);
                const SeenSurface& other = f.surfaces[q];
                if (!same_side(s, other)) continue;
                const float w = f_exp(kNormalPower * (dot(s.shading, other.shading) - 1) - plane_distance(s, other));
                const bool ring = off > 0 && dx * dx <= 1 && dy * dy <= 1;
                add_to_pool(diffuse, centre.diffuse, source[q].diffuse, f.light[q].diffuse, noise[q].diffuse, w, ring);
                add_to_pool(specular, centre.specular, source[q].specular, f.light[q].specular, noise[q].specular, w, ring);
                total += w;
            }
        finish_pool(diffuse, total, out.diffuse, deviation.diffuse, samples.diffuse);
        finish_pool(specular, total, out.specular, deviation.specular, samples.specular);
    }
    filtered[i] = out;
    deviations[i] = deviation;
    f.samples[i] = samples;
}

// Weighted mean of one signal and its variance.
struct Average {
    Vec3 color;
    float split, total, squares, sum_wv, sum_w2v;
};
__device__ Average begin_average(const Signal& s, float variance, float w) {
    return {s.color * w, s.split * w, w, w * w, variance * w, variance * w * w};
}
// A real edge shows in both chains, an outlier only in one, so the chain counts that brings two pixels closer together.
__device__ void add_to_average(Average& a, const Signal& centre, const Signal& s, float vc, float v, float weight,
                               float geometry) {
    const float distance2 = chain_distance2(s.color - centre.color, s.split - centre.split);
    const float w = weight * f_exp(geometry - f_sqrt(distance2 / (kColorEdge * kColorEdge * (vc + v) + 1e-12f)));
    a.color = a.color + s.color * w;
    a.split += s.split * w;
    a.total += w;
    a.squares += w * w;
    a.sum_wv += w * v;
    a.sum_w2v += w * w * v;
}
__device__ Signal end_average(const Average& a, float correlation, float& deviation) {
    deviation = f_sqrt(variance_of_mean(a.total, a.squares, a.sum_wv, a.sum_w2v, correlation));
    return {a.color / a.total, a.split / a.total};
}

__global__ void wavelet(Pass f, const Signals* source, const Noise* noise, Signals* filtered, Noise* deviations, u32 pass) {
    const u32 i = index();
    if (i >= f.pixels) return;
    const SeenSurface s = f.surfaces[i];
    const Signals centre = source[i];
    if (s.depth <= 0) {
        filtered[i] = centre;
        deviations[i] = {0, 0};
        return;
    }
    const Int2 g = place_of(f, i);
    const int step = 1 << pass;
    const bool wide = pass_is_wide(pass);
    const float vd = noise[i].diffuse * noise[i].diffuse, vs = noise[i].specular * noise[i].specular;
    Average diffuse = begin_average(centre.diffuse, vd, 0.25f), specular = begin_average(centre.specular, vs, 0.25f);
    // A glossy lobe turns with the normal: the sharper it is, the closer the normals have to agree.
    const float r2 = f.lobes[i].x * f.lobes[i].x, power = f_max(0.5f / f_max(r2 * r2, 1e-4f), kNormalPower);
    const float lobe = f_max(f.lobes[i].y, 0.5f), falloff = step * step / (2 * lobe * lobe);
    const Noise own = f.samples[i];
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const int off = dx * dx + dy * dy;
            if (off == 0 || (wide && off == 1) || !inside(f, g.x + dx * step, g.y + dy * step)) continue;
            const u32 q = u32(g.y + dy * step) * f.width + u32(g.x + dx * step);
            const SeenSurface& other = f.surfaces[q];
            if (!same_side(s, other)) continue;
            const float kernel = wide ? 0.1875f : off == 1 ? 0.125f : 0.0625f;
            const float turn = dot(s.shading, other.shading) - 1, plane = plane_distance(s, other);
            const Noise n = noise[q], count = f.samples[q];
            // Pixels with fewer samples count less. Not the other way round: more samples also mean an older history.
            add_to_average(diffuse, centre.diffuse, source[q].diffuse, vd, n.diffuse * n.diffuse,
                           kernel * f_min(count.diffuse / own.diffuse, 1), kNormalPower * turn - plane);
            add_to_average(specular, centre.specular, source[q].specular, vs, n.specular * n.specular,
                           kernel * f_min(count.specular / own.specular, 1), power * turn - plane - falloff * off);
        }
    const float correlation = pass_correlation(pass);
    filtered[i].diffuse = end_average(diffuse, correlation, deviations[i].diffuse);
    filtered[i].specular = end_average(specular, correlation, deviations[i].specular);
}

// --- Outlines of lights ------------------------------------------------------------------------------------

// Lights are bright enough for a sliver thinner than a pixel to matter, and no pixel centre may ever hit one. So every
// pixel that the outline of a light passes through gets the exact area that the light covers in it: `marks` adds up
// areas, and the pixel of the film, still free, what the lights contribute. Both are fixed-point sums, so the order of
// the threads does not show. The flags say that rays have to decide: something hides a part of the light, or it also
// reflects.
constexpr float kAreaUnit = 16777216;
constexpr u32 kPartlyHidden = 0x80000000u, kReflects = 0x40000000u;
constexpr float kBrightestSum = 128;  // of the film, in units of the brightest light

struct LightPlane {
    Vec3 normal;  // as long as the light is large
    float size, height, farthest;
};
__device__ LightPlane light_plane(const Pass& f, const LightTriangle& l) {
    const Vec3 corner = l.v0 - f.camera.position;
    return {l.area_normal, length(l.area_normal), dot(l.area_normal, corner),
            dot(corner, f.camera.forward) +
                f_max(f_max(dot(l.edge1, f.camera.forward), dot(l.edge2, f.camera.forward)), 0)};
}

// What the pixel centres around g say about a light that covers the pixel. In doubt: one of them shows something in
// front of the light, its own mesh included, or another light. Unseen: all of them show something in front.
enum LightView { Seen, InDoubt, Unseen };
__device__ LightView look_around(const Pass& f, Int2 g, u32 light, u32 instance, const LightPlane& plane) {
    bool doubt = false, seen = false;
    for (int k = 0; k < 9; ++k) {
        const int x = g.x + k % 3 - 1, y = g.y + k / 3 - 1;
        if (!inside(f, x, y)) continue;
        const SeenSurface& s = f.surfaces[u32(y) * f.width + u32(x)];
        if (s.depth <= 0) {
            seen = true;
            continue;
        }
        const u32 other = s.instance & ~kSeenFromFront;
        if (other != instance && s.instance != other && is_light(f, other)) return InDoubt;
        LightPlane p = plane;
        if (s.time != kAnyTime) {
            // The surface was there at the time of its ray. Of its own mesh the light knows where it was then.
            if (other != instance) return InDoubt;
            p = light_plane(f, light_at(f.world, light, s.time));
        }
        const float above = dot(p.normal, s.position - f.camera.position) - p.height;
        const bool in_front = s.depth < p.farthest && above > ray_offset(s.depth) * p.size;
        doubt = doubt || in_front;
        seen = seen || !in_front;
    }
    return !doubt ? Seen : seen ? InDoubt : Unseen;
}

// Adds a light as it is at step `k` of `steps` to the rows `band`, `band` + `bands` and so on.
__device__ void mark_outline(const Pass& f, u32 light, u32 k, u32 steps, u32 band, u32 bands, float brightest) {
    const float share = 1.0f / steps;
    const LightTriangle l = light_at(f.world, light, (k + 0.5f) * share);
    const Vec3 v0 = light_corner(l) - f.camera.position;
    if (dot(l.area_normal, v0) >= 0) return;  // dark side
    const Vec3 corners[3] = {v0, v0 + l.edge1, v0 + l.edge2};
    // Clip against a plane just in front of the eye.
    constexpr float near = 1e-3f;
    Vec2 outline[4];
    u32 count = 0;
    float lowest = 1e30f, highest = -1e30f;
    for (u32 i = 0; i < 3; ++i) {
        const Vec3 a = corners[i], b = corners[(i + 1) % 3];
        const float da = dot(a, f.camera.forward), db = dot(b, f.camera.forward);
        for (u32 end = 0; end < 2; ++end) {
            if (end == 0 ? da < near : (da < near) == (db < near)) continue;
            const Vec3 p = end == 0 ? a : a + (b - a) * ((near - da) / (db - da));
            const FilmPoint film = camera_project(f.camera, f.camera.position + p, f.width, f.height);
            outline[count++] = {film.x, film.y};
            lowest = f_min(lowest, film.y);
            highest = f_max(highest, film.y);
        }
    }
    if (count < 3 || !(highest > 0 && lowest < f.height)) return;
    float turn = 0;  // twice the area, with a sign that tells which way the outline turns
    for (u32 i = 0; i < count; ++i) {
        const Vec2 a = outline[i], b = outline[(i + 1) % count], o = outline[0];
        turn += (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    }
    Vec2 inwards[4];  // unit normals of the edges
    for (u32 i = 0; i < count; ++i) {
        const Vec2 a = outline[i], b = outline[(i + 1) % count];
        const float x = b.x - a.x, y = b.y - a.y, size = f_sqrt(x * x + y * y);
        const float scale = size > 0 ? (turn > 0 ? 1 : -1) / size : 0;
        inwards[i] = {-y * scale, x * scale};
    }
    const u32 instance = f.world.lights[light].instance;
    const LightPlane plane = light_plane(f, l);
    const Vec3 color = l.emission / brightest;
    const u32 reflects = f.max_bounces && scatters(f.world.materials[f.world.instances[instance].material]) ? kReflects : 0;
    const u32 own_points = steps > 1 ? 3u << (2 * k) : 0xffffffffu;
    const u32 first_row = u32(f_max(lowest, 0));
    const float last_row = f_min(highest, f.height);
    for (u32 row = first_row + (band + bands - first_row % bands) % bands; row < last_row; row += bands) {
        const float y = row;
        RowCrossing crossings[4];
        float lo = 1e30f, hi = -1e30f, inner_lo = 1e30f, inner_hi = -1e30f;
        u32 through = 0;  // edges that cross the whole row
        for (u32 i = 0; i < count; ++i) {
            const Vec2 a = outline[i], b = outline[(i + 1) % count];
            const RowCrossing c = cross_row(a.x, a.y - y, b.x, b.y - y);
            crossings[i] = c;
            if (c.height == 0) continue;
            lo = f_min(lo, f_min(c.x0, c.x1));
            hi = f_max(hi, f_max(c.x0, c.x1));
            if (f_abs(c.height) < 1) continue;
            ++through;
            inner_lo = f_min(inner_lo, f_max(c.x0, c.x1));
            inner_hi = f_max(inner_hi, f_min(c.x0, c.x1));
        }
        inner_lo = -f_floor(-inner_lo);
        inner_hi = f_floor(inner_hi);
        for (float x = f_floor(f_max(lo, 0)); x < f_min(hi, f.width); x += 1) {
            // Between two edges that cross the whole row lie pixels that are covered entirely. Their centres show the
            // light already, unless it is there for a part of the time only.
            const bool whole = through == 2 && x >= inner_lo && x < inner_hi;
            if (whole && steps == 1) {
                x = inner_hi - 1;
                continue;
            }
            float area = 0;
            for (u32 i = 0; i < count && !whole; ++i)
                area += crossing_area({crossings[i].height, crossings[i].x0 - x, crossings[i].x1 - x});
            area = whole ? share : f_abs(area) * share;
            const u32 units = u32(area * kAreaUnit + 0.5f), pixel = row * f.width + u32(x);
            if (!units) continue;
            if (f.marks[pixel] & kPartlyHidden) continue;  // no use any more
            const LightView view = look_around(f, {int(x), int(row)}, light, instance, plane);
            // A light that moves is drawn wherever it is, behind a wall as well. There the pixel is like any other.
            if (steps > 1 && view == Unseen) continue;
            atomicAdd(f.marks + pixel, units);
            u32 flags = view == Seen ? reflects : reflects | kPartlyHidden;
            u32* sum = reinterpret_cast<u32*>(f.film + pixel);
            const float scale = area * (4294967296.0f / kBrightestSum);
            atomicAdd(sum, u32(color.x * scale + 0.5f));
            atomicAdd(sum + 1, u32(color.y * scale + 0.5f));
            atomicAdd(sum + 2, u32(color.z * scale + 0.5f));

            // Two lights that cover the same one of 32 points are in front of each other. Whichever comes second finds
            // that out. Neighbours share an edge and nothing else, so a point almost on it counts for neither. Each
            // point belongs to one half of a step of the shutter interval.
            u32 covered = 0;
            for (u32 i = 0; i < 32; ++i) {
                if (!(own_points >> i & 1u)) continue;
                const float px = unit_float(reverse_bits32(i)) + 1.0f / 64, py = unit_float(sobol_dim1(i)) + 1.0f / 64;
                bool in = true;
                for (u32 e = 0; e < count && in && !whole; ++e)
                    in = inwards[e].x * (px + (x - outline[e].x)) + inwards[e].y * (py + (y - outline[e].y)) > 1e-3f;
                if (in) covered |= 1u << i;
            }
            if (atomicOr(f.edges + pixel, covered) & covered) flags |= kPartlyHidden;
            if (flags) atomicOr(f.marks + pixel, flags);
        }
    }
}

__global__ void mark_lights(Pass f, u32 steps, u32 bands, float brightest) {
    const u32 i = index(), lines = steps * bands, light = i / lines;
    if (light >= f.light_count) return;
    const u32 step = i % lines / bands;
    const auto& m = f.world.instances[f.world.lights[light].instance].transform;
    const u32 own_steps = m.open == m.close ? 1 : steps;
    if (step < own_steps) mark_outline(f, light, step, own_steps, i % bands, bands, brightest);
}

// --- Resolve -------------------------------------------------------------------------------------------------

// Takes filtered signals back to radiance.
__device__ Vec3 reflected(const Material& m, float cos_o, const Signals& s) {
    return m.base_color * s.diffuse.color * diffuse_transmission(m, cos_o) + s.specular.color * specular_albedo(m, cos_o);
}
__device__ float cos_to_eye(const Pass& f, const SeenSurface& s) {
    return dot(s.shading, normalize(f.camera.position - s.position));
}

// An edge of a mesh counts as well as the border between two.
__device__ bool neighbours_differ(const Pass& f, Int2 g, const SeenSurface& s) {
    for (int k = 0; k < 9; ++k) {
        const int x = g.x + k % 3 - 1, y = g.y + k / 3 - 1;
        if (k == 4 || !inside(f, x, y)) continue;
        const SeenSurface& other = f.surfaces[u32(y) * f.width + u32(x)];
        if (other.instance != s.instance) return true;
        if (s.depth > 0 && (dot(s.shading, other.shading) < 0.9f ||
                            !on_same_plane(s.position, s.geometric, other.position, s.depth, 0.02f)))
            return true;
    }
    return false;
}

// Writes pixels that show one surface and queues the others. Also tells the next frame how many samples the pixel could
// still use.
__global__ void resolve(Pass f, const Signals* signals, const Noise* noise) {
    const u32 i = index();
    if (i >= f.pixels) return;
    const SeenSurface s = f.surfaces[i];
    Vec3 color = f.environment;
    float needed = 0;
    if (s.depth > 0) {
        const Material m = material_of(f, s);
        const float cos_o = cos_to_eye(f, s);
        color = emitted(m, s.instance & kSeenFromFront) + reflected(m, cos_o, signals[i]);
        // One sample would leave the variance times the number of samples behind the filter.
        const float diffuse = luminance(m.base_color) * diffuse_transmission(m, cos_o),
                    specular = luminance(specular_albedo(m, cos_o)), unit = 1 / (luminance(color) + 0.01f);
        const float rd = noise[i].diffuse * diffuse * unit, rs = noise[i].specular * specular * unit;
        const float nd = samples_of(f.light[i].diffuse), ns = samples_of(f.light[i].specular);
        needed = f_max(rd * rd * nd / (3 * kGoodDiffuse) - f_min(nd, 2 * kDiffuseMemory),
                       rs * rs * ns / (3 * kGoodSpecular) - f_min(ns, 2 * specular_memory(m.roughness)));
        // A reflection that has lost its history gets a few samples whatever its noise looks like.
        if (specular > 0.05f * diffuse) needed = f_max(needed, kReflectionSamples - ns);
        needed = f_clamp(needed, 0, f.total_spp + kMaxExtraSamples);
    }
    const bool differ = neighbours_differ(f, place_of(f, i), s);
    u32 mark = f.marks[i];
    // A light that fills the pixel, in one piece or in several, is a surface like any other.
    if (!differ && f_abs(float(mark & ~kReflects) / kAreaUnit - 1) < 1e-3f) f.marks[i] = mark = 0;
    if (!mark) f.film[i] = color;
    f.needs[i] = {needed, !differ};
    if (mark || differ) f.edges[atomicAdd(f.queues + Edges, 1u)] = i;
}

// Filtered light for a surface point inside a pixel, taken from the pixel centres nearby that show the same surface.
__device__ bool gather(const Pass& f, const Signals* signals, Int2 g, float x, float y, const SeenSurface& s, int radius,
                       Signals& out) {
    float total = 0;
    out = {};
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
            if (!inside(f, g.x + dx, g.y + dy)) continue;
            const u32 q = u32(g.y + dy) * f.width + u32(g.x + dx);
            const SeenSurface& other = f.surfaces[q];
            if (!same_side(s, other)) continue;
            const float cosine = dot(other.shading, s.shading);
            if (cosine < 0.8f || !on_same_plane(s.position, s.geometric, other.position, s.depth, 0.02f)) continue;
            const float ex = g.x + dx + 0.5f - x, ey = g.y + dy + 0.5f - y;
            const float w = f_exp(-(ex * ex + ey * ey) * 1.5f + 32 * (cosine - 1));
            out.diffuse.color = out.diffuse.color + signals[q].diffuse.color * w;
            out.specular.color = out.specular.color + signals[q].specular.color * w;
            total += w;
        }
    if (total <= 0) return false;
    out.diffuse.color = out.diffuse.color / total;
    out.specular.color = out.specular.color / total;
    return true;
}

// Light at a surface point that no pixel centre around shows, which leaves no filtered light to take: a path of two
// scattering events. Such places are slivers, so its noise hardly matters.
__device__ Vec3 shade(const Pass& f, HitItem h, Vec3 direction, float t, u32 key, unsigned long long& paths,
                      unsigned long long& shadows) {
    Vec3 sum = vec3(0), throughput = vec3(1);
    for (u32 depth = 0; depth < min_u32(f.max_bounces, 2); ++depth) {
        const Surface s = surface(f.world, h, -direction, t);
        const Material m = f.world.materials[f.world.instances[h.instance].material];
        if (!scatters(m)) break;
        const ShadingPoint x = shading_point(s.position, s.normals.geometric, s.normals.shading, -direction, m);
        const u32 dim = depth * 4;
        const Reservoir c = choose_light(f, x, kExtraCandidates, kLightShare, path_sample(key, dim),
                                         path_sample(key, dim + 1), t);
        if (c.light != kNoLight) {
            const LightTriangle l = light_at(f.world, c.light, t);
            const LightContribution value = light_contribution(x, l, c.b1, c.b2, kLightShare);
            if (value.target > 0) {
                ++shadows;
                if (visible(f, x.origin, value.direction, value.distance, t))
                    sum = sum + throughput * (m.base_color * value.diffuse + value.specular) * l.emission * c.weight;
            }
        }
        const Vec3 wi = sample_direction(x.brdf, path_sample(key, dim + 2).x, path_sample(key, dim + 3));
        direction = to_world(x.basis, wi);
        if (!(x.brdf.wo.z > 0 && wi.z > 0 && dot(x.normal, direction) > 0)) break;
        const BrdfTerms terms = eval_brdf_terms(m, x.brdf, wi);
        if (!(terms.pdf > 0)) break;
        throughput = throughput * (m.base_color * terms.diffuse + terms.specular) * (wi.z / terms.pdf);
        h = closest(f.world, x.origin, direction, 1e30f, t);
        ++paths;
        if (h.instance == kNoHit) return sum + throughput * f.environment;
        const Surface next = surface(f.world, h, -direction, t);
        const auto& in = f.world.instances[h.instance];
        if (next.normals.front && in.first_light != kNoLight) {
            const float pdf = area_to_solid_angle(f.world.lights[in.first_light + h.primitive].pick_pdf * 2 / next.double_area,
                                                  h.distance * h.distance, -dot(next.normals.geometric, direction));
            sum = sum + throughput * f.world.materials[in.material].emission *
                            light_share_of_brdf(terms.pdf, pdf, kLightShare);
        }
    }
    return sum;
}

// What is seen beside the lights in a pixel on their outline, if all pixel centres around that do not show a light show
// one and the same surface.
__device__ bool light_behind(const Pass& f, const Signals* signals, Int2 g, Vec3& color) {
    float total = 0;
    SeenSurface first{};
    color = vec3(0);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            if (!inside(f, g.x + dx, g.y + dy)) continue;
            const u32 q = u32(g.y + dy) * f.width + u32(g.x + dx);
            const SeenSurface& s = f.surfaces[q];
            Vec3 c = f.environment;
            if (s.depth > 0) {
                const Material m = material_of(f, s);
                if (!is_black(emitted(m, s.instance & kSeenFromFront))) continue;
                c = reflected(m, cos_to_eye(f, s), signals[q]);
            }
            if (total == 0) first = s;
            else if (s.instance != first.instance || (s.depth > 0 && !same_surface(first, s))) return false;
            const float w = f_exp(-1.5f * (dx * dx + dy * dy));
            color = color + c * w;
            total += w;
        }
    if (total == 0) return false;
    color = color / total;
    return true;
}

// Pixels on an edge. What lights cover of them is known exactly. The rest is sampled with primary rays alone, and each
// hit is lit by the already filtered light of its own surface. No ray is needed where a single surface is behind the
// lights.
__global__ void edges(Pass f, const Signals* signals, float brightest) {
    const u32 i = index();
    if (i >= f.queues[Edges]) return;
    const u32 pixel = f.edges[i], mark = f.marks[pixel];
    const Int2 g = place_of(f, pixel);
    Vec3 lights = vec3(0), behind = vec3(0);
    float covered = 0;
    // With a flag it is much more. So it may be without one where lights are in front of each other.
    const bool exact = mark && float(mark) <= 1.001f * kAreaUnit;
    if (exact) {
        const u32* sum = reinterpret_cast<const u32*>(f.film + pixel);
        covered = f_min(float(mark) / kAreaUnit, 1);
        lights = vec3(float(sum[0]), float(sum[1]), float(sum[2])) * (brightest * kBrightestSum / 4294967296.0f);
        if (covered > 0.999f || light_behind(f, signals, g, behind)) {
            f.film[pixel] = lights + behind * (1 - covered);
            return;
        }
    }
    const u32 count = mark && !exact ? kOutlineRays : f.motion ? kMovingEdgeRays : kEdgeRays;
    const Sample2 place = frame_sample(f, pixel, kDimCoverage);
    const Sample3 start{place.x, place.y, frame_sample(f, pixel, kDimSurfaceTime).x};
    unsigned long long paths = count, shadows = 0;
    float used = 0;
    Vec3 sum = vec3(0);
    for (u32 k = 0; k < count; ++k) {
        const Sample3 u = sample_in_pixel(start, k);
        const float x = g.x + u.x, y = g.y + u.y;
        const Vec3 d = camera_direction(f.camera, x, y, f.width, f.height);
        const HitItem h = closest(f.world, f.camera.position, d, 1e30f, u.z);
        if (h.instance == kNoHit) {
            sum = sum + f.environment;
            used += 1;
            continue;
        }
        const SeenSurface s = seen_surface(f, h, d, u.z);
        const Material m = material_of(f, s);
        const Vec3 emission = emitted(m, s.instance & kSeenFromFront);
        if (exact && !is_black(emission)) continue;  // counted already
        sum = sum + emission;
        used += 1;
        if (!scatters(m)) continue;
        Signals light;
        if (gather(f, signals, g, x, y, s, 1, light) || gather(f, signals, g, x, y, s, 3, light))
            sum = sum + reflected(m, dot(s.shading, -d), light);
        else
            sum = sum + shade(f, h, d, u.z, pcg3d(pixel, f.frame * kOutlineRays + k, f.seed).z, paths, shadows);
    }
    behind = used > 0 ? sum / used : lights / f_max(covered, 1e-3f);
    f.film[pixel] = lights + behind * (1 - covered);
    atomicAdd(&f.counts->paths, paths);
    if (shadows) atomicAdd(&f.counts->shadows, shadows);
}

}  // namespace

void render_fast(FrameData d, const RenderConfig& c, const Geometry& geometry, Fast& fast, Timer& timer,
                 RenderStats& stats) {
    const u32 n = c.width * c.height;
    auto& now = fast.current;
    auto& old = fast.previous;
    // Light that has been scattered more or less often than now, or that was never filtered, is of no use.
    const bool history = c.continues && fast.state && fast.width == c.width && fast.height == c.height &&
                         fast.bounces == c.max_bounces && fast.denoise == c.denoise &&
                         scene::same_world(*fast.state, *geometry.state);
    const bool same_samples = history && scene::same_light_samples(*fast.state, *geometry.state);
    fast.state.reset();  // until this frame is done
    if (!history) {
        fast.seed = c.seed;
        fast.frame = fast.next_sample = 0;
    }
    const u32 fresh = history ? kRevealedSamples : c.hidden ? kHiddenFirstSamples : kFirstFrameSamples;
    // All paths of a round have a slot, so many samples take several rounds of equal size.
    u32 spp = c.spp;
    while (spp > 1 && (std::uint64_t{n} * spp > kMostSlots || c.spp % spp)) --spp;
    const u32 rounds = c.spp / spp * (c.denoise && !history ? std::max((fresh + c.spp - 1) / c.spp, 1u) : 1);

    Pass f{};
    f.width = c.width;
    f.height = c.height;
    f.pixels = n;
    f.spp = spp;
    f.total_spp = c.spp;
    f.layers = std::min(spp, 2u);
    f.max_bounces = c.max_bounces;
    f.light_count = d.params.light_count;
    f.seed = fast.seed;
    f.frame = fast.frame;
    f.first_sample = fast.next_sample;
    f.previous_sample = fast.first_sample;
    f.previous_layers = fast.layers;
    f.capacity = history && c.denoise ? n / 2 + threads : 0;
    f.history = history;
    f.denoise = c.denoise;
    f.reservoirs = c.restir && f.light_count && c.max_bounces;
    f.reuse = f.reservoirs && same_samples && fast.layers;
    f.known_light = history && c.denoise && c.max_bounces >= kUncutBounces;
    f.motion = geometry.motion;
    f.fresh_samples = fresh;
    f.environment = d.params.environment;
    // Between surfaces that send back more light than they get, light would grow from frame to frame without end. The
    // Metal kernels stop at the end of half precision, which is as far above the brightest light.
    const float brightest = std::max(geometry.brightest_light, max_component(f.environment));
    f.most_light = brightest > 0 ? 1024 * brightest : 1;
    f.camera = d.params.camera;
    f.previous_camera = history ? fast.camera : f.camera;
    f.world = d.world;
    f.counts = d.counts;
    f.film = d.film;
    const u32 slots = n * spp + f.capacity;
    f.surfaces = now.surfaces.reserve(n);
    f.previous_surfaces = old.surfaces.get();
    f.tracks = fast.tracks.reserve(n);
    f.reservoir = f.reservoirs ? now.reservoirs.reserve(std::size_t{n} * f.layers) : nullptr;
    f.previous_reservoirs = old.reservoirs.get();
    f.slots = fast.slots.reserve(slots);
    f.names = fast.names.reserve(std::max(f.capacity, 1u));
    f.extra = fast.extra.reserve(n);
    for (int i : {0, 1}) f.rays[i] = fast.rays[i].reserve(slots);
    f.shadows = fast.shadows.reserve(slots);
    f.sums = rounds > 1 ? fast.sums.reserve(n) : nullptr;
    f.light = now.light.reserve(n);
    f.previous_light = old.light.get();
    f.previous_signals = old.signals.get();
    f.needs = now.needs.reserve(n);
    f.previous_needs = old.needs.get();
    f.lobes = fast.lobes.reserve(n);
    f.samples = fast.samples.reserve(n);
    f.marks = fast.marks.reserve(n);
    f.edges = fast.edges.reserve(n);
    f.queues = fast.queues.reserve(Queues);
    // The last pass of the filter writes the first of these, which is kept for the next frame.
    Signals* signals[] = {now.signals.reserve(n), fast.scratch.reserve(n)};
    Noise* noise[] = {fast.noise[0].reserve(n), fast.noise[1].reserve(n)};
    timer.start();

    const u32 screen = blocks(n), all = blocks(slots);
    const auto mark = [&](Stage stage) { if (c.profile) timer.mark(stage); };
    primary<<<screen, threads>>>(f, rounds);
    timer.mark(Primary);
    if (f.reservoirs) {
        reservoirs<<<screen, threads>>>(f);
        timer.mark(Resample);
    }
    if (f.history) top_up<<<screen, threads>>>(f);
    for (u32 round = 0; round < rounds; ++round) {
        f.round = round;
        f.first_sample = fast.next_sample + round * spp;
        if (round) {
            clear_queues<<<1, 1>>>(f, Rays0, Shadows);
            clear_queues<<<1, 1>>>(f, Rays1, Rays1);
        }
        start_paths<<<all, threads>>>(f);
        mark(Raygen);
        if (f.light_count && c.max_bounces) {
            shadow<<<all, threads>>>(f, true);
            clear_queues<<<1, 1>>>(f, Shadows, Shadows);
            mark(Shadow);
        }
        for (u32 depth = 1; depth <= c.max_bounces; ++depth) {
            if (depth > kSingleBounces) {
                finish_paths<<<all, threads>>>(f, depth);
                mark(Trace);
                break;
            }
            bounce<<<all, threads>>>(f, depth);
            clear_queues<<<1, 1>>>(f, (depth - 1) & 1u, (depth - 1) & 1u);
            mark(Trace);
            if (f.light_count && depth < c.max_bounces) {
                shadow<<<all, threads>>>(f, false);
                clear_queues<<<1, 1>>>(f, Shadows, Shadows);
                mark(Shadow);
            }
        }
        if (round + 1 < rounds) collect<<<screen, threads>>>(f);
        mark(Accumulate);
    }
    if (!c.profile) timer.mark(Trace);

    static_assert(kWaveletPasses % 2 == 0);
    temporal<<<screen, threads>>>(f, signals[c.denoise ? 1 : 0], noise[c.denoise ? 1 : 0]);
    timer.mark(c.denoise ? Temporal : Accumulate);
    if (c.denoise) {
        variance<<<screen, threads>>>(f, signals[1], noise[1], signals[0], noise[0]);
        for (u32 pass = 0; pass < kWaveletPasses; ++pass) {
            const u32 from = pass & 1u, to = from ^ 1u;
            wavelet<<<screen, threads>>>(f, signals[from], noise[from], signals[to], noise[to], pass);
        }
        timer.mark(Atrous);
    }
    if (!c.hidden && f.light_count) {
        const u32 steps = geometry.motion ? kLightSteps : 1;
        const u32 bands = std::clamp(kLightThreads / std::max(f.light_count * steps, 1u), 16u, 2048u);
        mark_lights<<<blocks(f.light_count * steps * bands), threads>>>(f, steps, bands, geometry.brightest_light);
    }
    resolve<<<screen, threads>>>(f, signals[0], noise[0]);
    if (!c.hidden) edges<<<screen, threads>>>(f, signals[0], geometry.brightest_light);
    timer.mark(Coverage);

    stats.waves = rounds;
    std::swap(now, old);
    fast.camera = f.camera;
    fast.state = geometry.state;
    fast.width = c.width;
    fast.height = c.height;
    fast.bounces = c.max_bounces;
    fast.denoise = c.denoise;
    fast.layers = f.reservoirs ? f.layers : 0;
    fast.first_sample = fast.next_sample;
    fast.next_sample += rounds * spp;
    ++fast.frame;
}

}  // namespace sora::hal::gpu
