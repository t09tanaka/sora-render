// Light samples by way of mirrors, as a stage of its own behind shade(), whose registers it would otherwise take. Runs
// on the jobs that shade() leaves and exists only for scenes that have such mirrors and lights for them. The arithmetic is in
// include/sora/shared/manifold.h.

// Sets up the indirect dispatch.
kernel void prepare_mirrors(device QueueState& queues [[buffer(kBufQueues)]]) {
    queues.mirror_groups[0] = (queues.mirror_count + kGroupSize - 1) / kGroupSize;
    queues.mirror_groups[1] = queues.mirror_groups[2] = 1;
}

static ScatterEval scattering(Material m, Vec3 wo, Vec3 wi) {
    if (kWholeSurface) return eval_surface(m, wo, wi, 1.0f / m.ior);
    const BrdfEval e = eval_brdf(m, wo, wi);
    ScatterEval s;
    s.value = e.f * wi.z;
    s.pdf = e.pdf;
    s.filter_pdf = e.filter_pdf;
    return s;
}

// The surface that looks for light, ready to be evaluated for many directions.
struct MirrorReceiver {
    Vec3 origin, geometric;
    Material material;
    Frame frame;
    Vec3 wo;
};

// What a solution brings to a path with a throughput of one if nothing is in the way.
static Vec3 mirrored_light(World world, LightNodes tree, constant GpuMirrors& mirrors, constant SkyLights& sky,
                           constant Fog& fog, thread const MirrorReceiver& receiver, device const MirrorTriangle& triangle, MirrorSolution x,
                           MirrorQuery query, thread const LightPoint& light, float share) {
    const CurvedTriangle c = triangle.shape;
    const float width = triangle.width;
    const Vec3 point = c.v0 + c.e1 * x.b1 + c.e2 * x.b2;
    Vec3 way = point - receiver.origin, on = query.light;
    const float near_end = length(way);
    way = way / near_end;
    const Vec3 wi = to_local(receiver.frame, way);
    if (!(wi.z > 0.0f && dot(receiver.geometric, way) > 0.0f)) return vec3(0.0f);
    float far_end = 1e30f, light_pdf;
    if (query.far) {
        light_pdf = share * sun_pdf(sky);
    } else {
        on = query.light - point;
        far_end = length(on);
        on = on / far_end;
        if (!small_lamp(mirrors.instances[light.item.instance], far_end)) return vec3(0.0f);
        light_pdf = share * area_to_solid_angle(light.item.pick_pdf * 2.0f / light.double_area, far_end * far_end,
                                                -dot(light.normal, on));
        if (!(light_pdf > 0.0f)) return vec3(0.0f);
    }
    const ScatterEval first = scattering(receiver.material, receiver.wo, wi);
    const float density =
        mirror_density_at(mirror_density(c, x.b1, x.b2, receiver.origin, on, width), query.far ? 0.0f : 1.0f / far_end);
    if (!(first.pdf > 0.0f && density > 0.0f)) return vec3(0.0f);
    const Material m = world.materials[world.instances[triangle.instance].material];
    const Vec3 n = normalize(c.n0 + c.n1 * x.b1 + c.n2 * x.b2);
    const float odds = mirrors.lights.ratio * light_pdf * density / first.pdf;
    // The light sample that the mirror takes itself has its own chance to choose the lamp.
    if (kLightTree && width > 0.0f && !query.far) {
        const LightVertex lit_at = light_vertex(point, n, -way, m, kWholeSurface && crosses(m));
        light_pdf *= light_tree_pdf(tree, light_query(lit_at), tree.trails[light.index]) / light.item.pick_pdf;
    }
    ScatterEval second;
    if (width < 0.0f) {
        second.pdf = m.transmission * fresnel_refraction(f_min(-dot(n, way), 1.0f), 1.0f / m.ior).reflectance;
        second.value = vec3(second.pdf);
        light_pdf = 0.0f;
    } else {
        const Frame f = make_frame(n);
        second = scattering(m, to_local(f, -way), to_local(f, on));
    }
    Vec3 v = first.value * second.value * mirror_weight(odds, first.pdf, light_pdf, second.pdf) *
             (query.far ? Vec3(sky.sun_radiance) : light_emission(world, light, -on));
    if (kFog)
        v = v * (fog_transmittance(fog, receiver.origin, way, near_end) * fog_transmittance(fog, point, on, far_end));
    return v;
}

// One light sample of a rough surface by way of all mirrors: every point of them that reflects the light towards the surface
// counts, and one is traced, chosen by the light that it would bring if nothing were in the way. No other stage touches the
// radiance of a path meanwhile.
kernel void trace_mirrors(constant FrameParams& frame [[buffer(kBufFrame)]],
                          constant WaveParams& wave [[buffer(kBufWave)]],
                          constant StageParams& stage [[buffer(kBufStage)]],
                          constant Fog& fog [[buffer(kBufFog)]],
                          device const float* time [[buffer(kBufTime)]],
                          device Vec3* radiance [[buffer(kBufRadiance)]],
                          device const QueueState& queues [[buffer(kBufQueues)]],
                          device atomic_uint* stats [[buffer(kBufStats)]],
                          device const GpuInstance* instances [[buffer(kBufInstances)]],
                          device const Material* materials [[buffer(kBufMaterials)]],
                          device const LightItem* lights [[buffer(kBufLights)]],
                          device const GpuTexture* textures [[buffer(kBufTextures)]],
                          device const EmissionProfile* profiles [[buffer(kBufProfiles)]],
                          device const LightTriangle* light_triangles [[buffer(kBufLightTriangles)]],
                          constant SkyLights& sky [[buffer(kBufSky)]],
                          constant GpuMirrors& mirrors [[buffer(kBufMirrors)]],
                          Tlas tlas [[buffer(kBufTlas)]],
                          u32 i [[thread_position_in_grid]]) {
    if (i >= queues.mirror_count) return;
    const World world = {instances, materials, lights, textures, profiles, light_triangles};
    device const MirrorJob& job = mirrors.jobs[i];
    const u32 path = job.path_id, dim = kDimMirror + stage.depth * kDimsPerMirror;
    const Sample2 choice = path_random(frame, wave, path, dim + kDimMirrorChoice);
    const Sample2 u = path_random(frame, wave, path, dim + kDimMirrorLight);
    const Sample2 slope = sample_mirror_slope(path_random(frame, wave, path, dim + kDimMirrorSlope));
    const float t = time[path];
    const bool from_lamp = choice.x < mirrors.lights.lamp_share;
    LightPoint light;
    MirrorQuery query;
    query.from = job.origin;
    query.far = !from_lamp;
    if (from_lamp) {
        light = sample_light(world, frame.light_count, u, t);  // by its share, as what matters is where the mirrors are
        query.light = light.position;
        if (!(mirrors.instances[light.item.instance].lamp_radius2 > 0.0f)) return;
    } else {
        query.light = sample_sun(sky, u);
    }
    const float share = !kSkyLit ? 1.0f : from_lamp ? sky.lamp_share : sky.sun_share;
    MirrorReceiver receiver;
    receiver.origin = job.origin;
    receiver.geometric = job.geometric;
    receiver.material = materials[job.material];
    receiver.material.base_color = job.base_color;
    receiver.material.roughness = job.roughness;
    receiver.material.metallic = job.metallic;
    receiver.material.clearcoat_roughness = job.clearcoat_roughness;
    receiver.frame = make_frame(job.shading);
    receiver.wo = to_local(receiver.frame, job.wo);
    const float slope_length = f_sqrt(slope.x * slope.x + slope.y * slope.y);

    Selection s = begin_selection(choice.y);
    Vec3 value = vec3(0.0f), place = vec3(0.0f);
    float target = 0.0f;
    // Every thread looks for its next solution before any of them is evaluated, which takes much more code.
    u32 node = 0, triangle = 0, end = 0, part = 0, solved = 0;
    MirrorPatch bent;
    for (;;) {
        MirrorSolution x;
        x.found = false;
        while (!x.found) {
            if (part != 0) {
                x = next_mirror(bent, query, part);
                part = x.node;
                if (part == 0) ++triangle;
                continue;
            }
            while (triangle == end && node < mirrors.lights.node_count) {
                const MirrorNode n = mirrors.nodes[node];
                if (may_reflect(n, query, receiver.geometric, slope_length)) {
                    ++node;
                    triangle = n.first;
                    end = n.first + n.count;
                } else {
                    node = n.skip;
                }
            }
            if (triangle == end) break;
            const MirrorTriangle next = mirrors.triangles[triangle];
            if (!faces_light(next.shape, query, receiver.geometric)) {
                ++triangle;
                continue;
            }
            const float width = f_max(next.width, 0.0f);
            bent = mirror_patch(next.shape, slope.x * width, slope.y * width);
            solved = triangle;
            part = 1;
        }
        if (!x.found) break;
        x = settle_mirror(bent, query, x);
        if (!x.found) continue;
        device const MirrorTriangle& at = mirrors.triangles[solved];
        const Vec3 v =
            Vec3(job.throughput) *
            mirrored_light(world, light_nodes(stage), mirrors, sky, fog, receiver, at, x, query, light, share);
        const float weight = luminance(v);
        if (!(weight > 0.0f) || is_inf_bits(weight)) continue;
        s = select(s, weight);
        if (!s.taken) continue;
        value = v;
        target = weight;
        const CurvedTriangle c = at.shape;
        place = offset_origin(c.v0 + c.e1 * x.b1 + c.e2 * x.b2, normalize(cross(c.e1, c.e2)));
    }
    if (!(target > 0.0f)) return;

    // The way to the mirror, on which no pane may be, and the one from there to the light.
    const u32 pixel = wave_pixel(wave, path), sample = wave_sample(wave, path);
    const Vec3 way = place - receiver.origin;
    const float distance = length(way);
    const RayName name = {frame.seed, pixel, sample, to_mirror_segment(stage.depth)};
    const Surfaces all = all_surfaces(tlas, stage);
    u32 rays = 1;
    if (!blocked(all, world, receiver.origin, way / distance, distance, t, name) &&
        !(kPanes && trace(all, world, receiver.origin, way / distance, distance, t, name, 0.0f, kPaneRays).instance != kNoHit)) {
        ++rays;
        Vec3 on = query.light;
        float to_light = 1e30f;
        if (from_lamp) {
            on = light.position - place;
            to_light = length(on);
            on = on / to_light;
        }
        const Vec3 visible = visibility(all, world, place, on, to_light, t,
                                        {frame.seed, pixel, sample, from_mirror_segment(stage.depth)});
        if (!is_black(visible)) add_radiance(radiance, path, value * contribution_weight(s.sum, target) * visible);
    }
    atomic_fetch_add_explicit(&stats[1], rays, memory_order_relaxed);
}
