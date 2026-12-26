#include "hal/cuda/cuda_backend.hpp"
#include "sora/shared/vec.h"
#include "sora/shared/rng.h"
#include "sora/shared/sampling.h"
#include "sora/shared/brdf.h"
#include "sora/shared/wave_types.h"

namespace sora::hal::gpu {
namespace {

// Queue slots are transient. Only a path ID indexes these arrays, including
// the shutter sample, from generation through the last visibility test.
struct Paths {
    Vec3 *throughput, *radiance;
    float *time, *pdf;
    HitItem* hits;
    ShadowRayItem* shadows;
    u32* sizes;  // even rays, odd rays, shadows
};

__device__ Sample2 random_pair(FrameParams f, WaveParams w, u32 id, u32 dimension) {
    return sample_2d(f.sampler, f.seed, wave_pixel(w, id), wave_sample(w, id), dimension);
}

__global__ void raygen(FrameData f, WaveParams w, Paths p, RayItem* rays) {
    const u32 id = index(), n = w.pixel_count * w.sample_count;
    if (id >= n) return;
    if (!id) p.sizes[0] = n;
    const u32 pixel = wave_pixel(w, id);
    // The fast mode schedules a common upper bound for a tile. Only
    // active samples enter the continuation and visibility queues.
    if (f.primary && wave_sample(w, id) >= f.primary[pixel].samples) {
        rays[id] = {};
        return;
    }
    const auto frame = f.params;
    const Sample2 film = f.primary ? Sample2{0.5f, 0.5f} : random_pair(frame, w, id, kDimFilm);
    const Vec3 d = camera_direction(frame.camera, pixel % frame.width + film.x, pixel / frame.width + film.y,
                                    frame.width, frame.height);
    p.time[id] = f.primary && wave_sample(w, id) == 0 ? f.primary[pixel].time : random_pair(frame, w, id, kDimTime).x;
    p.throughput[id] = vec3(1);
    p.radiance[id] = vec3(0);
    p.pdf[id] = 0;
    rays[id] = {frame.camera.position, 1e30f, d, id};
}

__global__ void intersect(FrameData f, WaveParams w, Paths p, const RayItem* rays, u32 depth) {
    const u32 i = index(), count = p.sizes[depth & 1];
    if (!i) {
        if (depth || !f.primary) atomicAdd(&f.counts->paths, static_cast<unsigned long long>(count));
        p.sizes[1 - (depth & 1)] = p.sizes[2] = 0;
    }
    if (i >= count) return;
    const auto r = rays[i];
    if (r.t_max == 0) return;
    if (!depth && f.primary && wave_sample(w, i) == 0) p.hits[i] = f.primary[wave_pixel(w, i)].hit;
    else p.hits[i] = closest(f.world, r.origin, r.direction, r.t_max, p.time[r.path_id]);
}

__device__ ShadowRayItem direct(FrameData f, WaveParams w, u32 id, u32 dimension, ShadingPoint x,
                                Vec3 throughput, float t) {
    const World world = f.world;
    const auto u = random_pair(f.params, w, id, dimension);
    u32 lo = 0, hi = f.params.light_count - 1;
    while (lo < hi) {
        const u32 mid = lo + (hi - lo) / 2;
        if (u.x < world.lights[mid].cdf) hi = mid;
        else lo = mid + 1;
    }
    const auto l = world.lights[lo];
    const Triangle tri = triangle(world, l.instance, l.primitive, t);
    const auto b = sample_triangle(reuse_after_pick(u, l.cdf, l.pick_pdf));
    const float area = length(tri.normal());
    const Vec3 n = tri.normal() / area;
    const Vec3 delta = offset_origin(tri.at(b.x, b.y), n) - x.origin;
    const float distance = length(delta);
    const Vec3 wi = delta / distance, local = to_local(x.basis, wi);
    const float pdf = area_to_solid_angle(l.pick_pdf * 2 / area, distance * distance, -dot(n, wi));
    if (!(pdf > 0 && local.z > 0 && dot(x.normal, wi) > 0)) return {};
    const auto e = eval_brdf(x.material, x.brdf.wo, local);
    const Vec3 emission = world.materials[world.instances[l.instance].material].emission;
    const Vec3 color = throughput * e.f * emission * (mis_power(pdf, e.pdf) * local.z / pdf);
    return {x.origin, distance, wi, t, color, id};
}

__global__ void shade(FrameData f, WaveParams w, Paths p, const RayItem* rays, RayItem* next, u32 depth) {
    const u32 i = index();
    if (i >= p.sizes[depth & 1]) return;
    const RayItem ray = rays[i];
    if (ray.t_max == 0) return;
    const u32 id = ray.path_id;
    Vec3 beta = p.throughput[id];
    const HitItem h = p.hits[i];
    const auto frame = f.params;
    if (h.instance == kNoHit) {
        p.radiance[id] = p.radiance[id] + beta * frame.environment;
        return;
    }
    const float t = p.time[id];
    const auto& in = f.world.instances[h.instance];
    const auto m = f.world.materials[in.material];
    const Vec3 wo = -ray.direction;
    const Surface s = surface(f.world, h, wo, t);
    if (s.normals.front && in.first_light != kNoLight) {
        float weight = 1;
        if (depth) {
            const float pick = f.world.lights[in.first_light + h.primitive].pick_pdf;
            const float pdf = area_to_solid_angle(pick * 2 / s.double_area, h.distance * h.distance,
                                                  dot(s.normals.geometric, wo));
            weight = mis_power(p.pdf[id], pdf);
        }
        p.radiance[id] = p.radiance[id] + beta * m.emission * weight;
    }
    if (depth == frame.max_bounces) return;
    const u32 dim = kDimBounce + depth * kDimsPerBounce;
    const auto x = shading_point(s.position, s.normals.geometric, s.normals.shading, wo, m);
    if (frame.light_count) {
        // A reservoir stands for one NEE estimate. Extra samples each draw
        // a fresh light, with the same one-light vs one-BRDF MIS split.
        ShadowRayItem shadow{};
        if (depth == 0 && f.reservoirs && wave_sample(w, id) == 0) {
            const auto r = f.reservoirs[wave_pixel(w, id)];
            if (r.light != kNoLight) {
                const auto l = light_at(f.world, r.light, t);
                auto point = x;
                point.brdf.p_spec = specular_probability(m, x.brdf.wo.z);
                const auto c = light_contribution(point, l, r.b1, r.b2, 1);
                const Vec3 color = (m.base_color * c.diffuse + c.specular) * l.emission * r.weight;
                shadow = {x.origin, c.distance, c.direction, t, color, id};
            }
        } else {
            shadow = direct(f, w, id, dim + kDimLight, x, beta, t);
        }
        if (!is_black(shadow.radiance)) p.shadows[atomicAdd(p.sizes + 2, 1u)] = shadow;
    }
    const Sample2 lobe = random_pair(frame, w, id, dim + kDimLobeAndRoulette);
    const auto b = sample_brdf(m, x.brdf.wo, lobe.x, random_pair(frame, w, id, dim + kDimBsdf));
    if (b.pdf <= 0) return;
    const Vec3 wi = to_world(x.basis, b.wi);
    if (dot(x.normal, wi) <= 0) return;
    beta = beta * b.weight;
    const float survival = roulette_survival(beta, depth);
    if (is_black(beta) || lobe.y >= survival) return;
    p.throughput[id] = beta / survival;
    p.pdf[id] = b.pdf;
    next[atomicAdd(p.sizes + (1 - (depth & 1)), 1u)] = {x.origin, 1e30f, wi, id};
}

__global__ void shadow(FrameData f, Paths p) {
    const u32 i = index();
    if (!i) atomicAdd(&f.counts->shadows, static_cast<unsigned long long>(p.sizes[2]));
    if (i >= p.sizes[2]) return;
    const auto r = p.shadows[i];
    if (r.shutter_t != p.time[r.path_id]) atomicAdd(&f.counts->mismatch, 1ull);
    if (closest(f.world, r.origin, r.direction, r.t_max, r.shutter_t, true).instance == kNoHit)
        p.radiance[r.path_id] = p.radiance[r.path_id] + r.radiance;
}

__global__ void accumulate(FrameData f, WaveParams w, Paths p) {
    const u32 i = index();
    if (i >= w.pixel_count) return;
    const u32 samples = f.primary ? f.primary[w.first_pixel + i].samples : f.params.total_spp;
    Vec3 sum{};
    for (u32 j = 0; j < w.sample_count && w.first_sample + j < samples; ++j) {
        const Vec3 c = p.radiance[i * w.sample_count + j];
        if (valid(c, f.counts)) sum = sum + c;
    }
    Vec3& pixel = f.film[w.first_pixel + i];
    pixel = w.first_sample ? pixel + sum : sum;
    if (w.first_sample + w.sample_count == f.params.total_spp) pixel = pixel / float(samples);
}

}  // namespace

void trace_paths(FrameData f, const RenderConfig& config, Workspace& a, Timer& timer, RenderStats& stats) {
    const auto waves = plan_waves(config);
    const u32 n = waves.front().pixel_count * waves.front().sample_count;
    Paths p{a.throughput.reserve(n), a.radiance.reserve(n), a.time.reserve(n), a.pdf.reserve(n),
            a.hits.reserve(n), a.shadows.reserve(n), a.sizes.reserve(3)};
    RayItem* rays[] = {a.rays[0].reserve(n), a.rays[1].reserve(n)};
    stats.waves = static_cast<u32>(waves.size());
    stats.samples = std::uint64_t{config.width} * config.height * config.spp;
    for (WaveParams w : waves) {
        const u32 grid = blocks(w.pixel_count * w.sample_count);
        raygen<<<grid, threads>>>(f, w, p, rays[0]);
        if (config.profile) timer.mark(Raygen);
        for (u32 depth = 0; depth <= config.max_bounces; ++depth) {
            const u32 q = depth & 1;
            intersect<<<grid, threads>>>(f, w, p, rays[q], depth);
            if (config.profile) timer.mark(Trace);
            shade<<<grid, threads>>>(f, w, p, rays[q], rays[1 - q], depth);
            if (config.profile) timer.mark(Shade);
            if (depth < config.max_bounces && f.params.light_count) {
                shadow<<<grid, threads>>>(f, p);
                if (config.profile) timer.mark(Shadow);
            }
        }
        accumulate<<<blocks(w.pixel_count), threads>>>(f, w, p);
        check(cudaGetLastError());
        if (config.profile) timer.mark(Accumulate);
    }
    if (!config.profile) timer.mark(Trace);
}

}  // namespace sora::hal::gpu
