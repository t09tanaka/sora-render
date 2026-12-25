// Wavefront path tracing kernels: RayGen -> Intersect -> Shade -> Shadow -> Accumulate.
//
// All arithmetic lives in include/sora/shared; this file only moves records between buffers and
// drives the Metal intersector. Every ray is traced at time[path_id].
//
// Compiled at run time from an embedded, include-flattened copy (see cmake/EmbedShader.cmake).
#include <metal_stdlib>
#include <metal_raytracing>

#include "hal/metal/metal_types.h"
#include "sora/shared/tonemap.h"

using namespace sora;
using metal::atomic_fetch_add_explicit;
using metal::atomic_uint;
using metal::memory_order_relaxed;

typedef metal::raytracing::acceleration_structure<metal::raytracing::instancing, metal::raytracing::instance_motion> Tlas;
typedef metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing,
                                       metal::raytracing::instance_motion>
    Intersector;

static Intersector make_intersector(bool any_hit) {
    Intersector i;
    i.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    i.force_opacity(metal::raytracing::forced_opacity::opaque);
    i.accept_any_intersection(any_hit);
    return i;
}

static metal::raytracing::ray make_ray(Vec3 o, Vec3 d, float t_max) {
    return metal::raytracing::ray(metal::float3(o.x, o.y, o.z), metal::float3(d.x, d.y, d.z), 0.0f, t_max);
}

static void add_radiance(device Vec3* radiance, u32 path, Vec3 value) {
    Vec3 current = radiance[path];
    radiance[path] = current + value;
}

static Sample2 path_random(FrameParams frame, WaveParams wave, u32 path, u32 dimension) {
    return sample_2d(frame.sampler, frame.seed, wave_pixel(wave, path), wave_sample(wave, path), dimension);
}

struct Triangle {
    Vec3 v0, v1, v2;
};

static Triangle world_triangle(device const GpuInstance& in, u32 primitive, Affine m) {
    Triangle t;
    t.v0 = transform_point(m, in.positions[in.indices[primitive * 3]]);
    t.v1 = transform_point(m, in.positions[in.indices[primitive * 3 + 1]]);
    t.v2 = transform_point(m, in.positions[in.indices[primitive * 3 + 2]]);
    return t;
}

kernel void raygen(constant FrameParams& frame [[buffer(kBufFrame)]],
                   constant WaveParams& wave [[buffer(kBufWave)]],
                   device float* time [[buffer(kBufTime)]],
                   device Vec3* throughput [[buffer(kBufThroughput)]],
                   device Vec3* radiance [[buffer(kBufRadiance)]],
                   device float* bsdf_pdf [[buffer(kBufBsdfPdf)]],
                   device RayItem* rays [[buffer(kBufRaysOut)]],
                   device QueueState& queues [[buffer(kBufQueues)]],
                   u32 path [[thread_position_in_grid]]) {
    const u32 pixel = wave_pixel(wave, path);
    const Sample2 film = path_random(frame, wave, path, kDimFilm);
    const float x = float(pixel % frame.width) + film.x;
    const float y = float(pixel / frame.width) + film.y;
    time[path] = path_random(frame, wave, path, kDimTime).x;
    throughput[path] = vec3(1.0f);
    radiance[path] = vec3(0.0f);
    bsdf_pdf[path] = 0.0f;
    RayItem ray;
    ray.origin = frame.camera.position;
    ray.t_max = 1e30f;
    ray.direction = camera_direction(frame.camera, x, y, float(frame.width), float(frame.height));
    ray.path_id = path;
    rays[path] = ray;
    if (path == 0) queues.ray_count[0] = wave.pixel_count * wave.sample_count;
}

// Turns queue lengths into indirect dispatches and clears the queues about to be filled.
kernel void prepare_rays(constant StageParams& stage [[buffer(kBufStage)]],
                         device QueueState& queues [[buffer(kBufQueues)]],
                         device WaveStats& stats [[buffer(kBufStats)]]) {
    const u32 count = queues.ray_count[stage.in_queue];
    queues.ray_groups[0] = (count + kGroupSize - 1) / kGroupSize;
    queues.ray_groups[1] = 1;
    queues.ray_groups[2] = 1;
    queues.ray_count[stage.in_queue ^ 1u] = 0;
    queues.shadow_count = 0;
    stats.path_rays += count;
}

kernel void prepare_shadows(device QueueState& queues [[buffer(kBufQueues)]],
                            device WaveStats& stats [[buffer(kBufStats)]]) {
    queues.shadow_groups[0] = (queues.shadow_count + kGroupSize - 1) / kGroupSize;
    queues.shadow_groups[1] = 1;
    queues.shadow_groups[2] = 1;
    stats.shadow_rays += queues.shadow_count;
}

kernel void intersect(constant StageParams& stage [[buffer(kBufStage)]],
                      device const float* time [[buffer(kBufTime)]],
                      device const RayItem* rays [[buffer(kBufRaysIn)]],
                      device HitItem* hits [[buffer(kBufHits)]],
                      device const QueueState& queues [[buffer(kBufQueues)]],
                      Tlas tlas [[buffer(kBufTlas)]],
                      u32 i [[thread_position_in_grid]]) {
    if (i >= queues.ray_count[stage.in_queue]) return;
    const RayItem ray = rays[i];
    const auto r = make_intersector(false).intersect(make_ray(ray.origin, ray.direction, ray.t_max), tlas, 0xffu,
                                                     time[ray.path_id]);
    HitItem hit;
    hit.distance = r.distance;
    hit.instance = kNoHit;
    hit.primitive = 0;
    hit.b1 = 0.0f;
    hit.b2 = 0.0f;
    if (r.type == metal::raytracing::intersection_type::triangle) {
        hit.instance = r.instance_id;
        hit.primitive = r.primitive_id;
        hit.b1 = r.triangle_barycentric_coord.x;
        hit.b2 = r.triangle_barycentric_coord.y;
    }
    hits[i] = hit;
}

kernel void shade(constant FrameParams& frame [[buffer(kBufFrame)]],
                  constant WaveParams& wave [[buffer(kBufWave)]],
                  constant StageParams& stage [[buffer(kBufStage)]],
                  device const float* time [[buffer(kBufTime)]],
                  device Vec3* throughputs [[buffer(kBufThroughput)]],
                  device Vec3* radiance [[buffer(kBufRadiance)]],
                  device float* bsdf_pdf [[buffer(kBufBsdfPdf)]],
                  device const RayItem* rays [[buffer(kBufRaysIn)]],
                  device RayItem* next_rays [[buffer(kBufRaysOut)]],
                  device const HitItem* hits [[buffer(kBufHits)]],
                  device ShadowRayItem* shadows [[buffer(kBufShadows)]],
                  device atomic_uint* queues [[buffer(kBufQueues)]],
                  device const GpuInstance* instances [[buffer(kBufInstances)]],
                  device const Material* materials [[buffer(kBufMaterials)]],
                  device const LightItem* lights [[buffer(kBufLights)]],
                  u32 i [[thread_position_in_grid]]) {
    // QueueState seen as an array of atomics: [0], [1] ray counts, [2] shadow count.
    if (i >= atomic_load_explicit(&queues[stage.in_queue], memory_order_relaxed)) return;
    const RayItem ray = rays[i];
    const HitItem hit = hits[i];
    const u32 path = ray.path_id;
    Vec3 throughput = throughputs[path];
    if (hit.instance == kNoHit) {
        add_radiance(radiance, path, throughput * frame.environment);
        return;
    }
    const float t = time[path];
    device const GpuInstance& in = instances[hit.instance];
    const Material material = materials[in.material];
    const Affine m = lerp(Affine(in.open), Affine(in.close), t);
    const Triangle tri = world_triangle(in, hit.primitive, m);
    const float b0 = 1.0f - hit.b1 - hit.b2;
    const Vec3 position = tri.v0 * b0 + tri.v1 * hit.b1 + tri.v2 * hit.b2;
    const Vec3 area_normal = cross(tri.v1 - tri.v0, tri.v2 - tri.v0);
    const float double_area = length(area_normal);
    const Vec3 ng = area_normal / double_area;
    Vec3 ns = ng;
    if (in.normals) {
        const Vec3 n0 = in.normals[in.indices[hit.primitive * 3]];
        const Vec3 n1 = in.normals[in.indices[hit.primitive * 3 + 1]];
        const Vec3 n2 = in.normals[in.indices[hit.primitive * 3 + 2]];
        ns = normalize(transform_normal(m, n0 * b0 + n1 * hit.b1 + n2 * hit.b2));
    }
    const Vec3 wo = -ray.direction;
    const SurfaceNormals normals = orient_normals(ng, ns, wo);

    if (normals.front && in.first_light != kNoLight) {
        float weight = 1.0f;
        if (stage.depth > 0) {
            const float pick = lights[in.first_light + hit.primitive].pick_pdf;
            const float light_pdf =
                area_to_solid_angle(pick * 2.0f / double_area, hit.distance * hit.distance, dot(ng, wo));
            weight = mis_power(bsdf_pdf[path], light_pdf);
        }
        add_radiance(radiance, path, throughput * material.emission * weight);
    }
    if (stage.depth >= frame.max_bounces) return;

    const u32 dim = kDimBounce + stage.depth * kDimsPerBounce;
    const Frame basis = make_frame(normals.shading);
    const Vec3 wo_local = to_local(basis, wo);
    const Vec3 origin = offset_origin(position, normals.geometric);

    // Next event estimation: the light, like everything else, is evaluated at this path's time.
    if (frame.light_count > 0) {
        const Sample2 u = path_random(frame, wave, path, dim + kDimLight);
        u32 light = 0;
        for (u32 count = frame.light_count - 1; count > 0;) {  // first entry with u < cdf
            const u32 half_count = count / 2;
            if (u.x < lights[light + half_count].cdf) {
                count = half_count;
            } else {
                light += half_count + 1;
                count -= half_count + 1;
            }
        }
        const LightItem item = lights[light];
        device const GpuInstance& lin = instances[item.instance];
        const Triangle ltri = world_triangle(lin, item.primitive, lerp(Affine(lin.open), Affine(lin.close), t));
        const Sample2 b = sample_triangle(reuse_after_pick(u, item.cdf, item.pick_pdf));
        const Vec3 point = ltri.v0 * (1.0f - b.x - b.y) + ltri.v1 * b.x + ltri.v2 * b.y;
        const Vec3 lcross = cross(ltri.v1 - ltri.v0, ltri.v2 - ltri.v0);
        const float ldouble_area = length(lcross);
        const Vec3 ln = lcross / ldouble_area;
        const Vec3 to_light = offset_origin(point, ln) - origin;
        const float distance = length(to_light);
        const Vec3 wi = to_light / distance;
        const Vec3 wi_local = to_local(basis, wi);
        const float light_pdf =
            area_to_solid_angle(item.pick_pdf * 2.0f / ldouble_area, distance * distance, -dot(ln, wi));
        if (light_pdf > 0.0f && wi_local.z > 0.0f && dot(normals.geometric, wi) > 0.0f) {
            const BrdfEval e = eval_brdf(material, wo_local, wi_local);
            const float weight = mis_power(light_pdf, e.pdf) * wi_local.z / light_pdf;
            const Vec3 emission = materials[lin.material].emission;
            const Vec3 contribution = throughput * e.f * emission * weight;
            if (!is_black(contribution)) {
                ShadowRayItem s;
                s.origin = origin;
                s.t_max = distance;
                s.direction = wi;
                s.shutter_t = t;
                s.radiance = contribution;
                s.path_id = path;
                s.light = light;
                s.pad0 = s.pad1 = s.pad2 = 0;
                shadows[atomic_fetch_add_explicit(&queues[2], 1u, memory_order_relaxed)] = s;
            }
        }
    }

    const Sample2 lobe = path_random(frame, wave, path, dim + kDimLobeAndRoulette);
    const BrdfSample s = sample_brdf(material, wo_local, lobe.x, path_random(frame, wave, path, dim + kDimBsdf));
    if (s.pdf <= 0.0f) return;
    const Vec3 wi = to_world(basis, s.wi);
    if (dot(normals.geometric, wi) <= 0.0f) return;
    throughput = throughput * s.weight;
    const float survival = roulette_survival(throughput, stage.depth);
    if (is_black(throughput) || lobe.y >= survival) return;
    throughputs[path] = throughput / survival;
    bsdf_pdf[path] = s.pdf;
    RayItem next;
    next.origin = origin;
    next.t_max = 1e30f;
    next.direction = wi;
    next.path_id = path;
    next_rays[atomic_fetch_add_explicit(&queues[stage.in_queue ^ 1u], 1u, memory_order_relaxed)] = next;
}

// A path has at most one shadow ray per bounce, so radiance[path_id] has a single writer.
kernel void shadow(device const float* time [[buffer(kBufTime)]],
                   device Vec3* radiance [[buffer(kBufRadiance)]],
                   device const ShadowRayItem* shadows [[buffer(kBufShadows)]],
                   device const QueueState& queues [[buffer(kBufQueues)]],
                   device atomic_uint* stats [[buffer(kBufStats)]],
                   Tlas tlas [[buffer(kBufTlas)]],
                   u32 i [[thread_position_in_grid]]) {
    if (i >= queues.shadow_count) return;
    const ShadowRayItem s = shadows[i];
    if (s.shutter_t != time[s.path_id]) atomic_fetch_add_explicit(&stats[4], 1u, memory_order_relaxed);
    const auto r = make_intersector(true).intersect(make_ray(s.origin, s.direction, s.t_max), tlas, 0xffu, s.shutter_t);
    if (r.type == metal::raytracing::intersection_type::none) add_radiance(radiance, s.path_id, s.radiance);
}

kernel void accumulate(constant WaveParams& wave [[buffer(kBufWave)]],
                       device const Vec3* radiance [[buffer(kBufRadiance)]],
                       device Vec3* film [[buffer(kBufFilm)]],
                       device atomic_uint* stats [[buffer(kBufStats)]],
                       u32 local_pixel [[thread_position_in_grid]]) {
    Vec3 sum = vec3(0.0f);
    u32 nans = 0, infs = 0;
    for (u32 s = 0; s < wave.sample_count; ++s) {
        const Vec3 c = radiance[local_pixel * wave.sample_count + s];
        if (is_nan_bits(c.x) || is_nan_bits(c.y) || is_nan_bits(c.z)) {
            ++nans;
        } else if (is_inf_bits(c.x) || is_inf_bits(c.y) || is_inf_bits(c.z)) {
            ++infs;
        } else {
            sum = sum + c;
        }
    }
    add_radiance(film, wave.first_pixel + local_pixel, sum);
    if (nans > 0) atomic_fetch_add_explicit(&stats[2], nans, memory_order_relaxed);
    if (infs > 0) atomic_fetch_add_explicit(&stats[3], infs, memory_order_relaxed);
}

kernel void tonemap(constant FrameParams& frame [[buffer(kBufFrame)]],
                    device const Vec3* film [[buffer(kBufFilm)]],
                    device Vec3* linear [[buffer(kBufLinear)]],
                    device metal::uchar4* rgba [[buffer(kBufRgba)]],
                    u32 i [[thread_position_in_grid]]) {
    const Vec3 c = Vec3(film[i]) / float(frame.total_spp);
    linear[i] = c;
    const Vec3 d = tonemap_agx(c, frame.exposure_scale);
    rgba[i] = metal::uchar4(quantize_unorm8(d.x), quantize_unorm8(d.y), quantize_unorm8(d.z), 255);
}
