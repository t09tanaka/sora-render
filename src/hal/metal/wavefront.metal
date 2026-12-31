// Wavefront path tracing kernels: RayGen -> Intersect -> Medium -> (its shadow rays) -> Shade -> Shadow -> Accumulate.
//
// All arithmetic lives in include/sora/shared; this file only moves records between buffers and
// drives the Metal intersector. Every ray is traced at time[path_id].
//
// Compiled at run time from an embedded, include-flattened copy (see cmake/EmbedShader.cmake), once
// for each value of SORA_MOTION. What a scene does not use is left out of its kernels.

constant u32 kFeatures [[function_constant(kConstantFeatures)]];
constant bool kTextures = (kFeatures & kFeatureTextures) != 0;
constant bool kCutouts = (kFeatures & kFeatureCutouts) != 0;
constant bool kGlass = (kFeatures & kFeatureGlass) != 0;
constant bool kEnvironmentMap = (kFeatures & kFeatureEnvironmentMap) != 0;
constant bool kFog = (kFeatures & kFeatureFog) != 0;
constant bool kNormalMaps = (kFeatures & kFeatureNormalMaps) != 0;
constant bool kLayers = (kFeatures & kFeatureLayers) != 0;
constant bool kRoughGlass = (kFeatures & kFeatureRoughGlass) != 0;
constant bool kPanes = (kFeatures & kFeaturePanes) != 0;
constant bool kSun = (kFeatures & kFeatureSun) != 0;
constant bool kSpots = (kFeatures & kFeatureSpots) != 0;
constant bool kCameraMotion = (kFeatures & kFeatureCameraMotion) != 0;
constant bool kHidden = (kFeatures & kFeatureHidden) != 0;
constant bool kMirrors = (kFeatures & kFeatureMirrors) != 0;  // see manifold.metal
constant bool kLightTree = (kFeatures & kFeatureLightTree) != 0;
constant bool kStillApart = (kFeatures & kFeatureStillApart) != 0;
constant bool kSkyLit = kEnvironmentMap || kSun;  // light samples may also go to the map and the sun
constant bool kWholeSurface = kLayers || kRoughGlass;  // eval_surface() instead of eval_brdf()
constant bool kAov [[function_constant(kConstantAov)]];
constant bool kBlueNoise [[function_constant(kConstantBlueNoise)]];
constant bool kVerify [[function_constant(kConstantVerify)]];
constant bool kAdaptive [[function_constant(kConstantAdaptive)]];

static u32 nth_pixel(GpuWave w, u32 n) {
    const u32 place = w.first_pixel + n;
    return kAdaptive && w.pixels ? w.pixels[place] : place;
}
static u32 wave_pixel(GpuWave w, u32 path) { return nth_pixel(w, path / w.sample_count); }
static u32 wave_sample(GpuWave w, u32 path) { return w.first_sample + path % w.sample_count; }

// What kernels know about the scene.
struct World {
    device const GpuInstance* instances;
    device const Material* materials;
    device const LightItem* lights;
    device const GpuTexture* textures;
    device const EmissionProfile* profiles;  // by material, only for kernels that take light samples
    device const LightTriangle* light_triangles;  // likewise, and as they are while the shutter opens
};

static void add_radiance(device Vec3* radiance, u32 path, Vec3 value) {
    Vec3 current = radiance[path];
    radiance[path] = current + value;
}

static Sample2 path_random(FrameParams frame, GpuWave wave, u32 path, u32 dimension) {
    // Compiled apart, so that the other samplers do not pay for it.
    const u32 pixel = wave_pixel(wave, path), sample = wave_sample(wave, path);
    if (kBlueNoise) return sample_2d_pixel(kSamplerBlueNoise, frame.seed, pixel, frame.width, sample, dimension);
    return sample_2d(frame.sampler, frame.seed, pixel, sample, dimension);
}

// Where an instance is at shutter time t.
static Affine place_at(device const GpuInstance& in, float t) {
#if SORA_MOTION
    return lerp(Affine(in.open), Affine(in.close), t);
#else
    return in.open;
#endif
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

static Tangents triangle_tangents(device const GpuInstance& in, u32 primitive, Triangle t) {
    Vec2 a = vec2(0.0f, 0.0f), b = a;
    if (in.uvs) {
        const Vec2 uv0 = in.uvs[in.indices[primitive * 3]];
        a = Vec2(in.uvs[in.indices[primitive * 3 + 1]]) + uv0 * -1.0f;
        b = Vec2(in.uvs[in.indices[primitive * 3 + 2]]) + uv0 * -1.0f;
    }
    return surface_tangents(t.v1 - t.v0, t.v2 - t.v0, a, b);
}

static float surface_coverage(World world, device const GpuInstance& in, u32 primitive, float b1, float b2) {
    const Material m = world.materials[in.material];
    float alpha = 1.0f;
    if (m.base_color_tex != kNoTexture)
        alpha = surface_alpha(world.textures, m.base_color_tex, in, primitive, b1, b2);
    return coverage(m, alpha);
}

// What decides whether a ray meets a surface that is only partly there, see hole_random().
struct RayName {
    u32 seed, pixel, sample, segment;
};
static bool meets(World world, RayName name, u32 instance, u32 primitive, float b1, float b2) {
    return hole_random(name.seed, name.pixel, name.sample, name.segment, instance, primitive) <
           surface_coverage(world, world.instances[instance], primitive, b1, b2);
}

// Does the ray come near a box within the distance t_max? Never says no wrongly: the box is widened by far more than rounding
// moves anything.
static bool may_meet(Vec3 low, Vec3 high, Vec3 origin, Vec3 direction, float t_max) {
    const float margin = 1e-5f * (1.0f + max_magnitude(origin) + f_max(max_magnitude(low), max_magnitude(high)));
    const metal::float3 o(origin.x, origin.y, origin.z);
    metal::float3 d(direction.x, direction.y, direction.z);
    d = metal::select(d, metal::float3(1e-20f), metal::abs(d) < 1e-20f);
    const metal::float3 a = (metal::float3(low.x, low.y, low.z) - margin - o) / d,
                        b = (metal::float3(high.x, high.y, high.z) + margin - o) / d;
    const metal::float3 near = metal::min(a, b), far = metal::max(a, b);
    return metal::max(metal::max(near.x, near.y), metal::max(near.z, 0.0f)) <=
           metal::min(metal::min(far.x, far.y), metal::min(far.z, t_max));
}

typedef metal::raytracing::acceleration_structure<metal::raytracing::instancing> StillTlas;  // the same as Tlas if nothing moves
typedef metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing> StillIntersector;

// All surfaces. With kStillApart, `tlas` has only those that move while the shutter is open. The others are in `still`, which
// rays get through much faster, as it knows no motion. Instances have the same numbers in both.
struct Surfaces {
    Tlas tlas;
    StillTlas still;
    Vec3 low, high;  // a box around what moves
};
static Surfaces all_surfaces(Tlas tlas, constant StageParams& stage) {
    return {tlas, stage.still_tlas, stage.moving_low, stage.moving_high};
}

static auto find(Tlas tlas, metal::raytracing::ray r, u32 mask, float t, bool any_hit) {
    return make_intersector(any_hit).intersect(r, tlas, mask SORA_AT_TIME(t));
}
#if SORA_MOTION
static auto find(StillTlas tlas, metal::raytracing::ray r, u32 mask, float, bool any_hit) {
    StillIntersector i;
    i.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    i.force_opacity(metal::raytracing::forced_opacity::opaque);
    i.accept_any_intersection(any_hit);
    return i.intersect(r, tlas, mask);
}
#endif

// Closest hit farther away than `from`, at shutter time t. A ray that finds a hole starts over behind it.
template <typename Structure>
static HitItem trace_in(Structure tlas, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name, float from,
                        u32 mask) {
    metal::raytracing::ray r = make_ray(origin, direction, t_max);
    if (kPanes) r.min_distance = from;
    HitItem hit;
    hit.b1 = 0.0f;
    hit.b2 = 0.0f;
    for (;;) {
        const auto found = find(tlas, r, mask, t, false);
        hit.distance = found.distance;
        hit.instance = kNoHit;
        hit.primitive = 0;
        if (found.type != metal::raytracing::intersection_type::triangle) return hit;
        hit.instance = kStillApart ? found.user_instance_id : found.instance_id;
        hit.primitive = found.primitive_id;
        hit.b1 = found.triangle_barycentric_coord.x;
        hit.b2 = found.triangle_barycentric_coord.y;
        if (!kCutouts || meets(world, name, hit.instance, hit.primitive, hit.b1, hit.b2)) return hit;
        r.min_distance = behind_hole(hit.distance);
    }
}

static float reach_of(HitItem hit, float t_max) { return hit.instance == kNoHit ? t_max : hit.distance; }

// Do we have to look at `all.tlas` as well, after `all.still`?
static bool near_moving(Surfaces all, Vec3 origin, Vec3 direction, float t_max) {
    return kStillApart && may_meet(all.low, all.high, origin, direction, t_max);
}

static HitItem trace(Surfaces all, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name,
                     float from = 0.0f, u32 mask = kAllRays) {
    if (!kStillApart) return trace_in(all.tlas, world, origin, direction, t_max, t, name, from, mask);
    const HitItem still = trace_in(all.still, world, origin, direction, t_max, t, name, from, mask);
    const float reach = reach_of(still, t_max);
    if (!near_moving(all, origin, direction, reach)) return still;
    const HitItem moving = trace_in(all.tlas, world, origin, direction, reach, t, name, from, mask);
    return moving.instance == kNoHit ? still : moving;
}

// Does a surface that may have holes block the way?
#if SORA_MOTION
static bool blocked_by_cutout(Tlas tlas, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name) {
    return trace_in(tlas, world, origin, direction, t_max, t, name, 0.0f, kCutoutRays).instance != kNoHit;
}
#endif
// Looks at every such surface on the way, in no particular order, without starting over. There is no query like that for
// what moves.
static bool blocked_by_cutout(StillTlas tlas, World world, Vec3 origin, Vec3 direction, float t_max, float, RayName name) {
    metal::raytracing::intersection_params params;
    params.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    params.force_opacity(metal::raytracing::forced_opacity::non_opaque);
    metal::raytracing::intersection_query<metal::raytracing::triangle_data, metal::raytracing::instancing> q;
    q.reset(make_ray(origin, direction, t_max), tlas, kCutoutRays, params);
    while (q.next()) {
        const metal::float2 b = q.get_candidate_triangle_barycentric_coord();
        const u32 instance = kStillApart ? q.get_candidate_user_instance_id() : q.get_candidate_instance_id();
        if (meets(world, name, instance, q.get_candidate_primitive_id(), b.x, b.y)) return true;
    }
    return false;
}

// Does anything but a pane block the way over the distance t_max, at shutter time t? Whatever has no holes is asked first,
// as any hit there settles it.
template <typename Structure>
static bool blocked_in(Structure tlas, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name) {
    const u32 solid = kCutouts || kPanes ? kOpaqueRays : kAllRays;
    if (find(tlas, make_ray(origin, direction, t_max), solid, t, true).type != metal::raytracing::intersection_type::none)
        return true;
    return kCutouts && blocked_by_cutout(tlas, world, origin, direction, t_max, t, name);
}
static bool blocked(Surfaces all, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name) {
    if (kStillApart) {
        if (blocked_in(all.still, world, origin, direction, t_max, t, name)) return true;
        if (!near_moving(all, origin, direction, t_max)) return false;
    }
    return blocked_in(all.tlas, world, origin, direction, t_max, t, name);
}

// What panes let through where nothing else is in the way. That depends on their order.
static Vec3 pane_transmittance(Surfaces all, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name) {
    PaneCrossing c = begin_crossing();
    float from = 0.0f;
    for (u32 face = 0; face < kMaxPaneFaces; ++face) {
        const HitItem hit = trace(all, world, origin, direction, t_max, t, name, from, kPaneRays);
        if (hit.instance == kNoHit) return end_crossing(c);
        device const GpuInstance& in = world.instances[hit.instance];
        Material m = world.materials[in.material];
        if (kTextures && m.base_color_tex != kNoTexture)  // nothing else counts for a pane
            m.base_color = m.base_color * sample_texture(world.textures, m.base_color_tex,
                                                         surface_uv(in, hit.primitive, hit.b1, hit.b2), false).color;
        const Triangle tri = world_triangle(in, hit.primitive, place_at(in, t));
        const float cosine = -dot(normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0)), direction);
        c = cross_face(c, m, hit.distance, f_abs(cosine), cosine > 0.0f);
        if (is_black(c.transmittance)) break;
        from = behind_hole(hit.distance);
    }
    return vec3(0.0f);
}

// Share of the light that arrives from the distance t_max, at shutter time t: all, nothing, or what panes let through.
static Vec3 visibility(Surfaces all, World world, Vec3 origin, Vec3 direction, float t_max, float t, RayName name) {
    if (blocked(all, world, origin, direction, t_max, t, name)) return vec3(0.0f);
    return kPanes ? pane_transmittance(all, world, origin, direction, t_max, t, name) : vec3(1.0f);
}

// A point chosen on one of the lights, at shutter time t.
struct LightPoint {
    LightItem item;  // `pick_pdf` is the chance that it had
    u32 index;
    Vec3 emission;  // of the material, only where nothing moves
    Vec3 position, normal;
    Vec3 axis;  // of its instance, only with spots
    float double_area;
    Sample2 barycentrics;
};
static LightPoint light_point(World world, u32 light, LightItem item, Sample2 b, float t);
static LightPoint sample_light(World world, u32 light_count, Sample2 u, float t) {
    u32 light = 0;
    for (u32 count = light_count - 1; count > 0;) {  // first entry with u < cdf
        const u32 half_count = count / 2;
        if (u.x < world.lights[light + half_count].cdf) {
            count = half_count;
        } else {
            light += half_count + 1;
            count -= half_count + 1;
        }
    }
    const LightItem item = world.lights[light];
    return light_point(world, light, item, sample_triangle(reuse_after_pick(u, item.cdf, item.pick_pdf)), t);
}

struct LightNodes {
    device const LightNode* nodes;
    device const u32* trails;
    LightNode node(u32 i) const {
        LightNode n = nodes[i];
        if (!kSpots) n.cos_edge = 0.0f;  // as it is, but this way the kernel need not ask
        return n;
    }
};
static LightNodes light_nodes(constant StageParams& stage) { return {stage.light_tree, stage.light_trails}; }
// The same with a lamp that suits a query. The chance of that takes the place of its share of all light.
static LightPoint sample_light(World world, LightNodes tree, LightQuery query, Sample2 u, float t) {
    const LightPick pick = sample_light_tree(tree, query, u.x);
    LightItem item = world.lights[pick.light];
    item.pick_pdf = pick.pdf;
    u.x = pick.u;
    return light_point(world, pick.light, item, sample_triangle(u), t);
}

static LightPoint light_point(World world, u32 light, LightItem item, Sample2 b, float t) {
    LightPoint p;
    p.item = item;
    p.index = light;
    p.barycentrics = b;
#if SORA_MOTION
    device const GpuInstance& in = world.instances[p.item.instance];
    const Affine m = place_at(in, t);
    const Triangle tri = world_triangle(in, p.item.primitive, m);
    const Vec3 point = tri.v0 * (1.0f - b.x - b.y) + tri.v1 * b.x + tri.v2 * b.y;
    const Vec3 area_normal = cross(tri.v1 - tri.v0, tri.v2 - tri.v0);
    p.double_area = length(area_normal);
    p.normal = area_normal / p.double_area;
    if (kSpots) p.axis = m.c0;
#else
    // The same without a look at the mesh.
    const LightTriangle l = world.light_triangles[light];
    const Vec3 point = light_corner(l) + l.edge1 * b.x + l.edge2 * b.y;
    const float area = length(l.area_normal);
    p.double_area = 2.0f * area;
    p.normal = l.area_normal / area;
    p.emission = l.emission;
    if (kSpots) p.axis = world.instances[p.item.instance].open.c0;
#endif
    p.position = offset_origin(point, p.normal);
    return p;
}

// Factor on the emission of a lamp with the normal n in direction d, away from it.
static float shape_of(World world, u32 material, Vec3 n, Vec3 axis, Vec3 d) {
    return emission_shape(world.profiles[material], n, axis, d);
}

// Light that a point of an emitter sends towards d, on average over the rays that find a hole there.
static Vec3 light_emission(World world, LightPoint p, Vec3 d) {
#if SORA_MOTION
    Vec3 emission = world.materials[world.instances[p.item.instance].material].emission;
#else
    Vec3 emission = p.emission;
#endif
    if (!kTextures && !kCutouts && !kSpots) return emission;
    device const GpuInstance& in = world.instances[p.item.instance];
    if (kTextures) {
        const u32 texture = world.materials[in.material].emission_tex;
        if (texture != kNoTexture)
            emission = emission * sample_texture(world.textures, texture,
                                                 surface_uv(in, p.item.primitive, p.barycentrics.x, p.barycentrics.y),
                                                 false).color;
    }
    if (kCutouts)
        emission = emission * surface_coverage(world, in, p.item.primitive, p.barycentrics.x, p.barycentrics.y);
    if (kSpots) emission = emission * shape_of(world, in.material, p.normal, p.axis, d);
    return emission;
}

// The environment map and the sun, as light samples see them.
struct Sky {
    constant SkyLights& lights;
    device const SkyTexel* table;
};

// A direction towards the environment map or the sun, whichever `source` says. No density means no sample.
struct SkyPoint {
    Vec3 direction, radiance;
    float pdf;
};
static SkyPoint sample_sky(World world, Sky sky, u32 environment_tex, u32 source, Sample2 u, Sample2 v) {
    SkyPoint p;
    const SkyLights s = sky.lights;
    if (kSun && source == kFromSun) {
        p.direction = sample_sun(s, u);
        p.radiance = s.sun_radiance;
        p.pdf = sun_pdf(s);
        return p;
    }
    p.pdf = 0.0f;
    if (!kEnvironmentMap) return p;
    const TableSlot y = table_slot(u.y, s.map_height), x = table_slot(u.x, s.map_width);
    const SkyTexel in_rows = sky.table[y.index];
    const u32 row = v.x < in_rows.threshold ? y.index : in_rows.alias;
    device const SkyTexel* columns = sky.table + s.map_height + row * s.map_width;
    const SkyTexel in_columns = columns[x.index];
    const u32 column = v.y < in_columns.threshold ? x.index : in_columns.alias;
    const Vec2 uv = texel_uv(column, row, x.fraction, y.fraction, s.map_width, s.map_height);
    p.direction = equirect_direction(uv);
    p.radiance = sample_texture(world.textures, environment_tex, uv, true).color;
    p.pdf = map_pdf(columns[column].density, p.direction);
    return p;
}

// What a ray sees that leaves the scene. Scattered ones share the map and the sun with the light samples. `mirrored`: see
// MirrorPath, for the sun.
static Vec3 sky_radiance(World world, Sky sky, constant FrameParams& frame, Vec3 d, bool scattered, float pdf,
                         float mirrored) {
    Vec3 sum = frame.environment;
    if (kEnvironmentMap) {
        const Vec2 uv = equirect_uv(d);
        float weight = 1.0f;
        if (scattered) {
            const u32 texel = texel_at(uv, sky.lights.map_width, sky.lights.map_height);
            weight = mis_power(pdf, sky.lights.map_share * map_pdf(sky.table[sky.lights.map_height + texel].density, d));
        }
        sum = sum + sample_texture(world.textures, frame.environment_tex, uv, true).color * weight;
    }
    if (kSun) {
        const SkyLights s = sky.lights;
        if (in_sun(s, d)) {
            const float light_pdf = s.sun_share * sun_pdf(s);
            float weight = scattered ? mis_power(pdf, light_pdf) : 1.0f;
            if (kMirrors) weight = mis_with_mirrors(weight, light_pdf * mirrored);
            sum = sum + s.sun_radiance * weight;
        }
    }
    return sum;
}

kernel void raygen(constant FrameParams& frame [[buffer(kBufFrame)]],
                   constant GpuWave& wave [[buffer(kBufWave)]],
                   constant CameraMotion& motion [[buffer(kBufCameraMotion)]],
                   device float* time [[buffer(kBufTime)]],
                   device Vec3* throughput [[buffer(kBufThroughput)]],
                   device Vec3* radiance [[buffer(kBufRadiance)]],
                   device float* bsdf_pdf [[buffer(kBufBsdfPdf)]],
                   device u32* medium [[buffer(kBufMedium)]],
                   device float* straight [[buffer(kBufStraight)]],
                   device RayCone* cones [[buffer(kBufCones)]],
                   device RayItem* rays [[buffer(kBufRaysOut)]],
                   device QueueState& queues [[buffer(kBufQueues)]],
                   constant GpuMirrors& mirrors [[buffer(kBufMirrors), function_constant(kMirrors)]],
                   u32 path [[thread_position_in_grid]]) {
    const u32 pixel = wave_pixel(wave, path);
    const Sample2 film = path_random(frame, wave, path, kDimFilm);
    const float x = float(pixel % frame.width) + film.x;
    const float y = float(pixel / frame.width) + film.y;
    time[path] = path_random(frame, wave, path, kDimTime).x;
    throughput[path] = vec3(1.0f);
    radiance[path] = vec3(0.0f);
    bsdf_pdf[path] = 0.0f;
    if (kGlass || kFog) medium[path] = kNoMedium;
    if (kPanes) straight[path] = kNoStraightWay;
    if (kMirrors) {
        MirrorPath none;
        none.density = vec3(0.0f);
        none.receiver = 0;
        mirrors.paths[path] = none;
    }
    CameraBasis camera = frame.camera;
    Lens lens = frame.lens;
    if (kCameraMotion) {
        camera = camera_at(camera, motion, time[path]);
        lens = lens_at(lens, motion, time[path]);
    }
    RayItem ray;
    ray.origin = camera.position;
    ray.t_max = 1e30f;
    ray.direction = distorted_direction(camera, frame.optics, x, y, float(frame.width), float(frame.height));
    if (kTextures) {
        RayCone cone;
        cone.width = 0.0f;
        cone.spread = frame.cone_scale * pixel_spread(camera, ray.direction, frame.height);
        cones[path] = cone;
    }
    if (lens.radius > 0.0f) {
        const LensRay through =
            thin_lens_ray(camera, lens, frame.optics, ray.direction, path_random(frame, wave, path, kDimLens));
        ray.origin = through.origin;
        ray.direction = through.direction;
    }
    ray.path_id = path;
    rays[path] = ray;
    if (path == 0) queues.ray_count[0] = wave.pixel_count * wave.sample_count;
}

// Puts the index of a ray on one of the lists of metal_types.h, if it is `wanted` there.
static void list_ray(device u32* lists, u32 list, constant GpuWave& wave, device u32& count, u32 ray, bool wanted) {
    const u32 place = append_simd((device atomic_uint*)&count, wanted ? 1u : 0u);
    if (wanted) lists[list * wave.pixel_count * wave.sample_count + place] = ray;
}
static u32 listed_ray(device const u32* lists, u32 list, constant GpuWave& wave, u32 place) {
    return lists[list * wave.pixel_count * wave.sample_count + place];
}

// See RenderBackend::seen_surfaces(). Surfaces with holes are there or not for all frames alike.
kernel void see(constant FrameParams& frame [[buffer(kBufFrame)]],
                constant StageParams& stage [[buffer(kBufStage)]],
                constant CameraMotion& motion [[buffer(kBufCameraMotion)]],
                constant float& t [[buffer(kBufTime)]],
                device HitItem* hits [[buffer(kBufHits)]],
                device const GpuInstance* instances [[buffer(kBufInstances)]],
                device const Material* materials [[buffer(kBufMaterials)]],
                device const LightItem* lights [[buffer(kBufLights)]],
                device const GpuTexture* textures [[buffer(kBufTextures)]],
                Tlas tlas [[buffer(kBufTlas)]],
                u32 pixel [[thread_position_in_grid]]) {
    CameraBasis camera = frame.camera;
    if (kCameraMotion) camera = camera_at(camera, motion, t);
    const Vec3 direction = distorted_direction(camera, frame.optics, float(pixel % frame.width) + 0.5f,
                                               float(pixel / frame.width) + 0.5f, float(frame.width), float(frame.height));
    const World world = {instances, materials, lights, textures, nullptr, nullptr};
    hits[pixel] = trace(all_surfaces(tlas, stage), world, camera.position, direction, 1e30f, t, RayName{0u, 0u, 0u, 0u}, 0.0f,
                        kHidden ? kCameraRays : kAllRays);
}

// Turns queue lengths into indirect dispatches and clears the queues about to be filled. The shadow
// rays of one bounce are traced side by side with the scattered rays that lead to the next.
kernel void prepare(constant StageParams& stage [[buffer(kBufStage)]],
                    device QueueState& queues [[buffer(kBufQueues)]],
                    device WaveStats& stats [[buffer(kBufStats)]]) {
    const u32 rays = queues.ray_count[stage.in_queue];
    const u32 shadows = stage.depth > 0 ? queues.shadow_count : 0;
    queues.ray_groups[0] = (rays + kGroupSize - 1) / kGroupSize;
    queues.shadow_groups[0] = (shadows + kGroupSize - 1) / kGroupSize;
    queues.ray_groups[1] = queues.ray_groups[2] = 1;
    queues.shadow_groups[1] = queues.shadow_groups[2] = 1;
    queues.medium_groups[0] = (rays + kMediumGroupSize - 1) / kMediumGroupSize;
    queues.medium_groups[1] = queues.medium_groups[2] = 1;
    queues.shadow_pending = shadows;
    queues.ray_count[stage.in_queue ^ 1u] = 0;
    queues.shadow_count = 0;
    queues.mirror_count = 0;
    queues.moving_ray_count = queues.moving_shadow_count = 0;
    queues.fog_count = queues.fog_sun_count = queues.pane_count = 0;
    stats.path_rays += rays;
    stats.shadow_rays += shadows;
}

// With kStillApart only past what stands still. The rays that may meet something else before that go to a queue of their own:
// the others would wait for them.
kernel void intersect(constant FrameParams& frame [[buffer(kBufFrame)]],
                      constant GpuWave& wave [[buffer(kBufWave)]],
                      constant StageParams& stage [[buffer(kBufStage)]],
                      device const float* time [[buffer(kBufTime)]],
                      device const RayItem* rays [[buffer(kBufRaysIn)]],
                      device u32* lists [[buffer(kBufRaysOut), function_constant(kStillApart)]],
                      device HitItem* hits [[buffer(kBufHits)]],
                      device QueueState& queues [[buffer(kBufQueues)]],
                      device const GpuInstance* instances [[buffer(kBufInstances)]],
                      device const Material* materials [[buffer(kBufMaterials)]],
                      device const LightItem* lights [[buffer(kBufLights)]],
                      device const GpuTexture* textures [[buffer(kBufTextures)]],
                      Tlas tlas [[buffer(kBufTlas)]],
                      u32 i [[thread_position_in_grid]]) {
    if (i >= queues.ray_count[stage.in_queue]) return;
    const RayItem ray = rays[i];
    const float t = time[ray.path_id];
    const World world = {instances, materials, lights, textures, nullptr, nullptr};
    const RayName name = {frame.seed, wave_pixel(wave, ray.path_id), wave_sample(wave, ray.path_id), path_segment(stage.depth)};
    const u32 mask = kHidden && stage.depth == 0 ? kCameraRays : kAllRays;
    if (!kStillApart) {
        hits[i] = trace_in(tlas, world, ray.origin, ray.direction, ray.t_max, t, name, 0.0f, mask);
        return;
    }
    const Surfaces all = all_surfaces(tlas, stage);
    const HitItem hit = trace_in(all.still, world, ray.origin, ray.direction, ray.t_max, t, name, 0.0f, mask);
    hits[i] = hit;
    list_ray(lists, kMovingRayList, wave, queues.moving_ray_count, i,
             near_moving(all, ray.origin, ray.direction, reach_of(hit, ray.t_max)));
}

// The rest of those rays.
kernel void intersect_moving(constant FrameParams& frame [[buffer(kBufFrame)]],
                             constant GpuWave& wave [[buffer(kBufWave)]],
                             constant StageParams& stage [[buffer(kBufStage)]],
                             device const float* time [[buffer(kBufTime)]],
                             device const RayItem* rays [[buffer(kBufRaysIn)]],
                             device const u32* lists [[buffer(kBufRaysOut)]],
                             device HitItem* hits [[buffer(kBufHits)]],
                             device const QueueState& queues [[buffer(kBufQueues)]],
                             device const GpuInstance* instances [[buffer(kBufInstances)]],
                             device const Material* materials [[buffer(kBufMaterials)]],
                             device const LightItem* lights [[buffer(kBufLights)]],
                             device const GpuTexture* textures [[buffer(kBufTextures)]],
                             Tlas tlas [[buffer(kBufTlas)]],
                             u32 place [[thread_position_in_grid]]) {
    if (place >= queues.moving_ray_count) return;
    const u32 i = listed_ray(lists, kMovingRayList, wave, place);
    const RayItem ray = rays[i];
    const HitItem hit = trace_in(tlas, {instances, materials, lights, textures, nullptr, nullptr}, ray.origin, ray.direction,
                                 reach_of(hits[i], ray.t_max), time[ray.path_id],
                                 {frame.seed, wave_pixel(wave, ray.path_id), wave_sample(wave, ray.path_id),
                                  path_segment(stage.depth)},
                                 0.0f, kHidden && stage.depth == 0 ? kCameraRays : kAllRays);
    if (hit.instance != kNoHit) hits[i] = hit;
}

// Dispatches for intersect_moving() and shadow_moving(), by what has been listed so far.
kernel void prepare_moving(device QueueState& queues [[buffer(kBufQueues)]]) {
    queues.moving_ray_groups[0] = (queues.moving_ray_count + kGroupSize - 1) / kGroupSize;
    queues.moving_shadow_groups[0] = (queues.moving_shadow_count + kGroupSize - 1) / kGroupSize;
    queues.moving_ray_groups[1] = queues.moving_ray_groups[2] = 1;
    queues.moving_shadow_groups[1] = queues.moving_shadow_groups[2] = 1;
}

// One estimate of the light that a segment of length `end` scatters from lamps towards its start. Candidates are a point on
// a lamp and one on the segment each. One is traced, chosen by the light that it would bring if nothing were in the way
// (resampled importance sampling, Talbot et al. 2005): the shadow ray that is left to be traced, black if there is none.
static ShadowRayItem fog_light(World world, LightNodes tree, constant FrameParams& frame, GpuWave wave, Fog fog, u32 depth,
                               RayItem ray, float end, float opacity, float t) {
    const u32 path = ray.path_id, dim = kDimMedium + depth * kDimsPerSegment, count = fog_candidates(depth);
    const Sample2 pick = path_random(frame, wave, path, dim + kDimMediumLight),
                  along = path_random(frame, wave, path, dim + kDimMediumDistance);
    const LightQuery query = light_along_segment(ray.origin, ray.direction, end, fog.anisotropy_g);
    Selection s = begin_selection(along.y);
    Vec3 value = vec3(0.0f), place = vec3(0.0f), way = vec3(0.0f);
    float target = 0.0f, distance = 0.0f;
    for (u32 i = 0; i < count; ++i) {
        Sample2 u = rotate_r2(pick, i);
        u.x = (float(i) + pick.x) / float(count);
        const LightPoint light = kLightTree ? sample_light(world, tree, query, u, t) : sample_light(world, frame.light_count, u, t);
        const FogPoint d = sample_fog_point(fog, ray.origin, ray.direction, end, opacity, light.position,
                                            fraction(along.x + float(i) * 0.61803399f));
        if (!(d.pdf > 0.0f)) continue;
        const Vec3 point = ray.origin + ray.direction * d.distance;
        const Vec3 to_light = light.position - point;
        const float length_ = length(to_light);
        const Vec3 wi = to_light / length_;
        const float light_pdf = area_to_solid_angle(light.item.pick_pdf * 2.0f / light.double_area, length_ * length_,
                                                    -dot(light.normal, wi));
        if (!(light_pdf > 0.0f)) continue;
        const Vec3 v = light_emission(world, light, -wi) *
                       (d.reached * phase_hg(fog.anisotropy_g, dot(ray.direction, wi)) *
                        fog_transmittance(fog, point, wi, length_) /
                        (light_pdf * d.pdf * float(count)));
        const float weight = luminance(v);
        s = select_finite(s, weight);
        if (!s.taken) continue;
        value = v;
        target = weight;
        place = point;
        way = wi;
        distance = length_;
    }
    ShadowRayItem shadow;
    shadow.origin = place;
    shadow.t_max = distance;
    shadow.direction = way;
    shadow.shutter_t = t;
    shadow.radiance = target > 0.0f ? value * contribution_weight(s.sum, target) : vec3(0.0f);
    shadow.path_id = path;
    return shadow;
}

// The same for the sun.
static Vec3 fog_sun(Surfaces all, World world, constant FrameParams& frame, GpuWave wave, Fog fog, SkyLights sky, u32 depth,
                    RayItem ray, float end, float opacity, float t, thread u32& shadow_rays) {
    const u32 path = ray.path_id, dim = kDimMedium + depth * kDimsPerSegment;
    const u32 count = fog_sun_samples(depth, frame.light_count > 0);
    const Sample2 disc = path_random(frame, wave, path, dim + kDimMediumSun);
    const float along = path_random(frame, wave, path, dim + kDimMediumRoulette).x;
    Vec3 sum = vec3(0.0f);
    for (u32 k = 0; k < count; ++k) {
        const FogSun s = sample_fog_sun(fog, sky, ray.origin, ray.direction, end, opacity, (float(k) + along) / float(count),
                                        rotate_r2(disc, k));
        if (is_black(s.radiance)) continue;
        ++shadow_rays;
        sum = sum + s.radiance * visibility(all, world, s.point, s.direction, 1e30f, t,
                                            {frame.seed, wave_pixel(wave, path), wave_sample(wave, path),
                                             fog_segment(depth, 1u + k)});
    }
    return sum / float(count);
}

// What the fog does to a segment of a path: it dims whatever lies at the end of it and adds the light that it scatters
// once towards the start. The shadow rays for that go to a queue. Few segments but the first look for light, so a
// threadgroup shares out those that do among as few of its threads as possible. Exists only for scenes with fog.
[[max_total_threads_per_threadgroup(kMediumGroupSize)]]
kernel void medium(constant FrameParams& frame [[buffer(kBufFrame)]],
                   constant GpuWave& wave [[buffer(kBufWave)]],
                   constant StageParams& stage [[buffer(kBufStage)]],
                   constant Fog& fog_params [[buffer(kBufFog)]],
                   device const float* time [[buffer(kBufTime)]],
                   device Vec3* throughputs [[buffer(kBufThroughput)]],
                   device Vec3* radiance [[buffer(kBufRadiance)]],
                   device const u32* media [[buffer(kBufMedium)]],
                   device const RayItem* rays [[buffer(kBufRaysIn)]],
                   device const HitItem* hits [[buffer(kBufHits)]],
                   device ShadowRayItem* shadows [[buffer(kBufShadows)]],
                   device FogTask* sun_tasks [[buffer(kBufRaysOut)]],
                   device atomic_uint* queues [[buffer(kBufQueues)]],
                   device const GpuInstance* instances [[buffer(kBufInstances)]],
                   device const Material* materials [[buffer(kBufMaterials)]],
                   device const LightItem* lights [[buffer(kBufLights)]],
                   device const GpuTexture* textures [[buffer(kBufTextures)]],
                   device const EmissionProfile* profiles [[buffer(kBufProfiles)]],
                   device const LightTriangle* light_triangles [[buffer(kBufLightTriangles)]],
                   threadgroup atomic_uint& task_count [[threadgroup(0)]],
                   threadgroup FogTask* tasks [[threadgroup(1)]],
                   u32 lane [[thread_index_in_threadgroup]],
                   u32 i [[thread_position_in_grid]]) {
    const Fog fog = fog_params;
    if (lane == 0) atomic_store_explicit(&task_count, 0u, memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (i < atomic_load_explicit(&queues[stage.in_queue], memory_order_relaxed) && media[rays[i].path_id] == kNoMedium) {
        const RayItem ray = rays[i];
        const u32 path = ray.path_id;
        const float end = hits[i].instance == kNoHit ? ray.t_max : hits[i].distance;
        const Vec3 throughput = throughputs[path];
        const FogPassage passage = fog_passage(fog, ray.origin, ray.direction, end);
        throughputs[path] = throughput * passage.transmittance;
        if (stage.depth < frame.max_bounces) {
            const Vec3 scattered = throughput * fog.scatter_albedo;
            add_radiance(radiance, path, scattered * fog.inscatter_radiance * (1.0f - passage.transmittance));
            const float survival = fog_survival(throughput, passage.opacity, stage.depth);
            const u32 dim = kDimMedium + stage.depth * kDimsPerSegment;
            if ((kSun || frame.light_count > 0) &&
                (survival >= 1.0f || path_random(frame, wave, path, dim + kDimMediumRoulette).y < survival))
                tasks[atomic_fetch_add_explicit(&task_count, 1u, memory_order_relaxed)] = {scattered / survival, i,
                                                                                           passage.opacity};
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device);
    if (lane >= atomic_load_explicit(&task_count, memory_order_relaxed)) return;

    const FogTask task = tasks[lane];
    if (kSun) sun_tasks[append_simd(&queues[kFogSunQueue], 1u)] = task;
    if (kSun && frame.light_count == 0) return;
    const RayItem ray = rays[task.ray];
    const float end = hits[task.ray].instance == kNoHit ? ray.t_max : hits[task.ray].distance;
    ShadowRayItem shadow = fog_light({instances, materials, lights, textures, profiles, light_triangles}, light_nodes(stage),
                                     frame, wave, fog, stage.depth, ray, end, task.opacity, time[ray.path_id]);
    shadow.radiance = shadow.radiance * task.weight;
    const bool lit = !is_black(shadow.radiance);
    const u32 place = append_simd(&queues[kFogQueue], lit ? 1u : 0u);
    if (lit) shadows[place] = shadow;
}

// Makes the shadow rays that medium() has left the ones to be traced.
kernel void prepare_fog(device QueueState& queues [[buffer(kBufQueues)]],
                        device WaveStats& stats [[buffer(kBufStats)]]) {
    queues.shadow_pending = queues.fog_count;
    queues.moving_shadow_count = 0;
    queues.shadow_groups[0] = (queues.fog_count + kGroupSize - 1) / kGroupSize;
    queues.fog_sun_groups[0] = (queues.fog_sun_count + kGroupSize - 1) / kGroupSize;
    queues.fog_sun_groups[1] = queues.fog_sun_groups[2] = 1;
    stats.shadow_rays += queues.fog_count;
}

// Light of the sun in the fog. A segment looks for it more than once, so one thread traces all of its rays: a path has a
// single writer here as well.
kernel void fog_sunlight(constant FrameParams& frame [[buffer(kBufFrame)]],
                         constant GpuWave& wave [[buffer(kBufWave)]],
                         constant StageParams& stage [[buffer(kBufStage)]],
                         constant Fog& fog_params [[buffer(kBufFog)]],
                         device const float* time [[buffer(kBufTime)]],
                         device Vec3* radiance [[buffer(kBufRadiance)]],
                         device const RayItem* rays [[buffer(kBufRaysIn)]],
                         device const FogTask* tasks [[buffer(kBufRaysOut)]],
                         device const HitItem* hits [[buffer(kBufHits)]],
                         device const QueueState& queues [[buffer(kBufQueues)]],
                         device atomic_uint* stats [[buffer(kBufStats)]],
                         device const GpuInstance* instances [[buffer(kBufInstances)]],
                         device const Material* materials [[buffer(kBufMaterials)]],
                         device const LightItem* lights [[buffer(kBufLights)]],
                         device const GpuTexture* textures [[buffer(kBufTextures)]],
                         constant SkyLights& sky [[buffer(kBufSky)]],
                         Tlas tlas [[buffer(kBufTlas)]],
                         u32 i [[thread_position_in_grid]]) {
    if (i >= queues.fog_sun_count) return;
    const Fog fog = fog_params;
    const FogTask task = tasks[i];
    const RayItem ray = rays[task.ray];
    const float end = hits[task.ray].instance == kNoHit ? ray.t_max : hits[task.ray].distance;
    u32 shadow_rays = 0;
    const Vec3 light = fog_sun(all_surfaces(tlas, stage), {instances, materials, lights, textures, nullptr, nullptr}, frame, wave, fog, sky,
                               stage.depth, ray, end, task.opacity, time[ray.path_id], shadow_rays);
    add_radiance(radiance, ray.path_id, light * task.weight);
    if (shadow_rays > 0) atomic_fetch_add_explicit(&stats[1], shadow_rays, memory_order_relaxed);
}

// What one path adds to the queues.
struct Scattering {
    RayItem ray;
    ShadowRayItem shadow;
    MirrorJob mirror;
    bool continues, lit, searches;
    bool mismatch;  // only with kVerify
};

static CurvedTriangle curved_triangle(device const GpuInstance& in, u32 primitive, Triangle t, Affine m) {
    CurvedTriangle c;
    c.v0 = t.v0;
    c.e1 = t.v1 - t.v0;
    c.e2 = t.v2 - t.v0;
    if (!in.normals) {
        c.n0 = cross(c.e1, c.e2);
        c.n1 = c.n2 = vec3(0.0f);
        return c;
    }
    c.n0 = transform_normal(m, in.normals[in.indices[primitive * 3]]);
    c.n1 = transform_normal(m, in.normals[in.indices[primitive * 3 + 1]]) - c.n0;
    c.n2 = transform_normal(m, in.normals[in.indices[primitive * 3 + 2]]) - c.n0;
    return c;
}

static Scattering scatter(constant FrameParams& frame, constant GpuWave& wave, constant StageParams& stage,
                          RayItem ray, HitItem hit, device const float* time, device Vec3* throughputs,
                          device Vec3* radiance, device float* bsdf_pdf, device u32* media, device float* straight,
                          device RayCone* cones, device SurfaceAov* aov, constant Fog& fog, World world, Sky sky,
                          constant GpuMirrors* mirrors) {
    Scattering out;
    out.continues = out.lit = out.searches = out.mismatch = false;
    const u32 path = ray.path_id;
    const LightNodes tree = light_nodes(stage);
    Vec3 throughput = throughputs[path];
    if (hit.instance == kNoHit) {
        if (kAov && stage.depth == 0) aov[path] = no_aov();
        float mirrored = 0.0f;  // stays so unless the sun counts, see build_mirrors()
        if (kMirrors && mirrors->lights.sun_share > 0.0f)
            mirrored = mirror_density_at(mirrors->paths[path].density, 0.0f);
        add_radiance(radiance, path,
                     throughput * sky_radiance(world, sky, frame, ray.direction, stage.depth > 0, bsdf_pdf[path], mirrored));
        return out;
    }
    const u32 medium = kGlass ? media[path] : kNoMedium;
    if (medium != kNoMedium) throughput = throughput * absorb(world.materials[medium].absorption, hit.distance);
    const float t = time[path];
    device const GpuInstance& in = world.instances[hit.instance];
    Material material = world.materials[in.material];
    const Affine m = place_at(in, t);
    const Triangle tri = world_triangle(in, hit.primitive, m);
    const Vec2 uv = kTextures ? surface_uv(in, hit.primitive, hit.b1, hit.b2) : vec2(0.0f, 0.0f);
    TextureFootprint footprint;
    RayCone cone;
    if (kTextures) {
        cone = cones[path];
        cone.width += cone.spread * hit.distance;
        footprint = cone_footprint(triangle_map(in, hit.primitive, tri.v1 - tri.v0, tri.v2 - tri.v0), ray.direction, cone.width,
                                   false, path_random(frame, wave, path, kDimTextures + stage.depth).x);
        material = textured(GpuImages{world.textures}, material, uv, footprint, false);
    }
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
    SurfaceNormals normals = orient_normals(ng, ns, wo);
    Tangents tangents;
    if (kNormalMaps || kLayers) tangents = triangle_tangents(in, hit.primitive, tri);
    if (kNormalMaps && material.normal_tex != kNoTexture) {
        const NormalSample n = sample_normals(GpuImages{world.textures}.image(material.normal_tex), uv, footprint);
        normals.shading =
            mapped_normal(normals.geometric, normals.shading, wo, tangents, n.value, material.normal_strength);
        material = with_spread(material, n.spread);
    }
    if (kAov && stage.depth == 0) aov[path] = surface_aov(material, normals.shading);

    // Is this the mirror on a way that the surface before may have found by a light sample? Then what `width` is.
    float mirror = 0.0f;
    CurvedTriangle curved;
    const float last_pdf = kMirrors ? float(bsdf_pdf[path]) : 0.0f;
    if (kMirrors && mirrors->paths[path].receiver != 0 && normals.front) {
        mirror = mirrors->instances[hit.instance].width;
        if (mirror != 0.0f) curved = curved_triangle(in, hit.primitive, tri, m);
        if (mirror != 0.0f && !usable_mirror(curved)) mirror = 0.0f;
    }

    if (normals.front && in.first_light != kNoLight) {
        float weight = 1.0f;
        if (stage.depth > 0) {
            const u32 lamp = in.first_light + hit.primitive;
            const float share = world.lights[lamp].pick_pdf, scattered_pdf = bsdf_pdf[path];
            // The chance that the light sample of the surface before had to choose this lamp. It took none for smooth glass.
            float pick = share;
            if (kLightTree && scattered_pdf != kDeltaPdf)
                pick = light_tree_pdf(tree, light_query(stage.light_vertices[path]), tree.trails[lamp]);
            const float distance = kPanes ? hit.distance + f_max(straight[path], 0.0f) : hit.distance;
            float light_pdf = area_to_solid_angle(pick * 2.0f / double_area, distance * distance, dot(ng, wo));
            if (kSkyLit) light_pdf *= sky.lights.lamp_share;
            weight = mis_power(scattered_pdf, light_pdf);
            if (kMirrors && small_lamp(mirrors->instances[hit.instance], distance))  // whose samples go by the share
                weight = mis_with_mirrors(weight, light_pdf * (share / pick) *
                                                      mirror_density_at(mirrors->paths[path].density, 1.0f / distance));
        }
        if (kSpots) weight *= shape_of(world, in.material, ng, m.c0, wo);
        add_radiance(radiance, path, throughput * material.emission * weight);
    }
    if (stage.depth >= frame.max_bounces) return out;

    const u32 dim = kDimBounce + stage.depth * kDimsPerBounce;
    const Frame basis = kLayers && material.anisotropy > 0.0f ? surface_frame(normals.shading, tangents)
                                                              : make_frame(normals.shading);
    const Vec3 wo_local = to_local(basis, wo);
    const Vec3 origin = offset_origin(position, normals.geometric);
    const float eta = normals.front ? 1.0f / material.ior : material.ior;
    // Where a path is on the other side of the surface.
    const Vec3 origin_behind = offset_origin(position, -normals.geometric);
    const u32 medium_behind = material.transmission > 0.0f ? (normals.front ? in.material : kNoMedium) : medium;
    bool receiver = false;
    if (kMirrors && medium == kNoMedium && stage.depth + 1 < frame.max_bounces && mirror_receiver(material)) {
        receiver = true;
        out.searches = path_random(frame, wave, path, kDimMirror + stage.depth * kDimsPerMirror + kDimMirrorChance).x < kMirrorChance;
        out.mirror.origin = origin;
        out.mirror.geometric = normals.geometric;
        out.mirror.shading = normals.shading;
        out.mirror.wo = wo;
        out.mirror.throughput = throughput;
        out.mirror.base_color = material.base_color;
        out.mirror.roughness = material.roughness;
        out.mirror.metallic = material.metallic;
        out.mirror.clearcoat_roughness = material.clearcoat_roughness;
        out.mirror.material = in.material;
        out.mirror.path_id = path;
    }

    const bool two_sided = kWholeSurface && crosses(material);
    const LightVertex lit_at = light_vertex(position, normals.shading, wo, material, two_sided);

    // Next event estimation: the light, like everything else, is evaluated at this path's time.
    if (kSkyLit || frame.light_count > 0) {
        LightChoice choice;
        choice.source = kFromLamps;
        choice.share = 1.0f;
        choice.u = path_random(frame, wave, path, dim + kDimLight);
        if (kSkyLit) choice = choose_light(sky.lights, choice.u);
        LightPoint light;
        SkyPoint beyond;
        bool behind = false;
        Vec3 start = origin, wi = vec3(0.0f);
        float distance = 1e30f, light_pdf = 0.0f;
        if (kSkyLit && choice.source != kFromLamps) {
            if (choice.share > 0.0f) {
                beyond = sample_sky(world, sky, frame.environment_tex, choice.source, choice.u,
                                    path_random(frame, wave, path, kDimSkyTable + stage.depth));
                wi = beyond.direction;
                light_pdf = beyond.pdf * choice.share;
                behind = two_sided && dot(normals.geometric, wi) < 0.0f;
                start = behind ? origin_behind : origin;
            }
        } else if (!kSkyLit || choice.share > 0.0f) {
            light = kLightTree ? sample_light(world, tree, light_query(lit_at), choice.u, t)
                               : sample_light(world, frame.light_count, choice.u, t);
            if (kVerify && kLightTree)
                out.mismatch =
                    light.item.pick_pdf != light_tree_pdf(tree, light_query(lit_at), tree.trails[light.index]);
            behind = two_sided && dot(normals.geometric, light.position - position) < 0.0f;
            start = behind ? origin_behind : origin;
            const Vec3 to_light = light.position - start;
            distance = length(to_light);
            wi = to_light / distance;
            light_pdf = area_to_solid_angle(light.item.pick_pdf * 2.0f / light.double_area, distance * distance,
                                            -dot(light.normal, wi));
            if (kSkyLit) light_pdf *= choice.share;
        }
        const Vec3 wi_local = to_local(basis, wi);
        const float side = behind ? -1.0f : 1.0f;
        if (light_pdf > 0.0f && side * wi_local.z > 0.0f && side * dot(normals.geometric, wi) > 0.0f) {
            const Vec3 emission =
                kSkyLit && choice.source != kFromLamps ? beyond.radiance : light_emission(world, light, -wi);
            Vec3 contribution;
            // Density of a light sample by way of this mirror over that of the scattered ray and this sample.
            float odds = 0.0f;
            if (kMirrors && mirror > 0.0f && !behind) {
                const bool lamp = !kSkyLit || choice.source == kFromLamps;
                if (lamp ? small_lamp(mirrors->instances[light.item.instance], distance)
                         : choice.source == kFromSun && mirrors->lights.sun_share > 0.0f)
                    odds = mirrors->lights.ratio / last_pdf *
                           mirror_density_at(mirror_density(curved, hit.b1, hit.b2, ray.origin, wi, mirror),
                                             lamp ? 1.0f / distance : 0.0f);
                if (kLightTree && lamp) odds *= world.lights[light.index].pick_pdf / light.item.pick_pdf;
            }
            if (kWholeSurface) {
                const ScatterEval e = eval_surface(material, wo_local, wi_local, eta);
                float weight = mis_power(light_pdf, e.pdf);
                if (kMirrors) weight = mis_with_mirrors(weight, odds);
                contribution = throughput * e.value * emission * (weight / light_pdf);
            } else {
                BrdfEval e = eval_brdf(material, wo_local, wi_local);
                if (kGlass) {
                    e.f = e.f * (1.0f - material.transmission);
                    e.pdf *= 1.0f - material.transmission;
                }
                float share = mis_power(light_pdf, e.pdf);
                if (kMirrors) share = mis_with_mirrors(share, odds);
                const float weight = share * wi_local.z / light_pdf;
                contribution = throughput * e.f * emission * weight;
            }
            const u32 through = behind ? medium_behind : medium;
            if (through != kNoMedium) contribution = contribution * absorb(world.materials[through].absorption, distance);
            else if (kFog) contribution = contribution * fog_transmittance(fog, start, wi, distance);
            if (!is_black(contribution)) {
                out.lit = true;
                out.shadow.origin = start;
                out.shadow.t_max = distance;
                out.shadow.direction = wi;
                out.shadow.shutter_t = t;
                out.shadow.radiance = contribution;
                out.shadow.path_id = path;
            }
        }
    }

    Sample2 lobe = path_random(frame, wave, path, dim + kDimLobeAndRoulette);
    Vec3 wi, next_origin = origin;
    float pdf, way = kNoStraightWay;
    float filter_pdf;  // what texture filters take for it, see BrdfSample
    MirrorPath mirrored;
    mirrored.density = vec3(0.0f);
    mirrored.receiver = receiver ? 1 : 0;
    float mirror_pdf = 0.0f;  // chance of this scattering, if light samples may have come by it
    if (kGlass && lobe.x < material.transmission && !(kRoughGlass && rough_glass(material))) {
        const GlassSample s =
            sample_glass(normals.geometric, normals.shading, wo, eta, lobe.x / material.transmission);
        wi = s.wi;
        pdf = filter_pdf = kDeltaPdf;
        if (kMirrors && mirror < 0.0f && !s.refracted && mirrors_at(normals.shading, wo, wi)) {
            mirror_pdf = material.transmission * fresnel_refraction(f_min(dot(normals.shading, wo), 1.0f), eta).reflectance;
            way = 0.0f;  // light samples by way of this mirror go on through panes
        }
        if (s.refracted) {
            throughput = throughput * material.base_color;
            next_origin = origin_behind;
            media[path] = medium_behind;
            if (kPanes && straight[path] >= 0.0f && is_pane(material)) {
                pdf = bsdf_pdf[path];
                way = straight[path] + hit.distance;
                if (kMirrors) mirrored.density = mirrors->paths[path].density;
            }
        }
    } else if (kWholeSurface) {
        const BrdfSample s =
            sample_surface(material, wo_local, eta, lobe.x, path_random(frame, wave, path, dim + kDimBsdf));
        if (s.pdf <= 0.0f) return out;
        wi = to_world(basis, s.wi);
        const bool behind = s.wi.z < 0.0f;
        const float height = dot(normals.geometric, wi);
        if (behind ? height >= 0.0f : height <= 0.0f) return out;
        throughput = throughput * s.weight;
        pdf = s.pdf;
        filter_pdf = s.filter_pdf;
        if (mirror > 0.0f && !behind) mirror_pdf = pdf;
        if (behind) mirrored.receiver = 0;
        if (behind) next_origin = origin_behind;
        if (behind && kGlass) media[path] = medium_behind;
        if ((behind ? medium_behind : medium) == kNoMedium) way = 0.0f;
    } else {
        if (kGlass) lobe.x = (lobe.x - material.transmission) / (1.0f - material.transmission);
        const BrdfSample s = sample_brdf(material, wo_local, lobe.x, path_random(frame, wave, path, dim + kDimBsdf));
        if (s.pdf <= 0.0f) return out;
        wi = to_world(basis, s.wi);
        if (dot(normals.geometric, wi) <= 0.0f) return out;
        throughput = throughput * s.weight;
        pdf = kGlass ? s.pdf * (1.0f - material.transmission) : s.pdf;
        filter_pdf = kGlass ? s.filter_pdf * (1.0f - material.transmission) : s.filter_pdf;
        if (mirror > 0.0f) mirror_pdf = pdf;
        if (medium == kNoMedium) way = 0.0f;
    }
    const float survival = roulette_survival(throughput, stage.depth);
    if (is_black(throughput) || lobe.y >= survival) return out;
    throughputs[path] = throughput / survival;
    bsdf_pdf[path] = pdf;
    if (kLightTree && filter_pdf != kDeltaPdf) stage.light_vertices[path] = lit_at;  // not for smooth glass, nor panes
    if (kMirrors) {
        if (mirror_pdf > 0.0f)
            mirrored.density = mirror_density(curved, hit.b1, hit.b2, ray.origin, wi, mirror) *
                               (mirrors->lights.ratio / (last_pdf * mirror_pdf));
        mirrors->paths[path] = mirrored;
    }
    if (kTextures) {
        if (!(way > 0.0f)) cone.spread += frame.cone_scale * bounce_spread(filter_pdf);  // unless straight on through a pane
        cones[path] = cone;
    }
    if (kPanes) straight[path] = way;
    out.continues = true;
    out.ray.origin = next_origin;
    out.ray.t_max = 1e30f;
    out.ray.direction = wi;
    out.ray.path_id = path;
    return out;
}

kernel void shade(constant FrameParams& frame [[buffer(kBufFrame)]],
                  constant GpuWave& wave [[buffer(kBufWave)]],
                  constant StageParams& stage [[buffer(kBufStage)]],
                  constant Fog& fog [[buffer(kBufFog)]],
                  device const float* time [[buffer(kBufTime)]],
                  device Vec3* throughputs [[buffer(kBufThroughput)]],
                  device Vec3* radiance [[buffer(kBufRadiance)]],
                  device float* bsdf_pdf [[buffer(kBufBsdfPdf)]],
                  device u32* media [[buffer(kBufMedium)]],
                  device float* straight [[buffer(kBufStraight)]],
                  device RayCone* cones [[buffer(kBufCones)]],
                  device SurfaceAov* aov [[buffer(kBufAov)]],
                  device const RayItem* rays [[buffer(kBufRaysIn)]],
                  device RayItem* next_rays [[buffer(kBufRaysOut)]],
                  device const HitItem* hits [[buffer(kBufHits)]],
                  device ShadowRayItem* shadows [[buffer(kBufShadows)]],
                  device atomic_uint* queues [[buffer(kBufQueues)]],
                  device atomic_uint* stats [[buffer(kBufStats), function_constant(kVerify)]],
                  device const GpuInstance* instances [[buffer(kBufInstances)]],
                  device const Material* materials [[buffer(kBufMaterials)]],
                  device const LightItem* lights [[buffer(kBufLights)]],
                  device const GpuTexture* textures [[buffer(kBufTextures)]],
                  device const EmissionProfile* profiles [[buffer(kBufProfiles)]],
                  device const LightTriangle* light_triangles [[buffer(kBufLightTriangles)]],
                  constant SkyLights& sky [[buffer(kBufSky)]],
                  device const SkyTexel* sky_table [[buffer(kBufSkyTable)]],
                  constant GpuMirrors& mirrors [[buffer(kBufMirrors), function_constant(kMirrors)]],
                  threadgroup atomic_uint* group_totals [[threadgroup(0)]],
                  threadgroup u32* group_bases [[threadgroup(1)]],
                  u32 lane [[thread_index_in_threadgroup]],
                  u32 i [[thread_position_in_grid]]) {
    Scattering s;
    s.continues = s.lit = s.searches = s.mismatch = false;
    constant GpuMirrors* mirrors_or_null = nullptr;
    if (kMirrors) mirrors_or_null = &mirrors;
    // QueueState seen as an array of atomics, whose first two are the ray counts.
    if (i < atomic_load_explicit(&queues[stage.in_queue], memory_order_relaxed))
        s = scatter(frame, wave, stage, rays[i], hits[i], time, throughputs, radiance, bsdf_pdf, media, straight, cones,
                    aov, fog,
                    {instances, materials, lights, textures, profiles, light_triangles}, {sky, sky_table}, mirrors_or_null);
    if (kVerify && s.mismatch) atomic_fetch_add_explicit(&stats[5], 1u, memory_order_relaxed);
    const u32 ray =
        append({&group_totals[0], &group_bases[0], lane}, &queues[stage.in_queue ^ 1u], s.continues ? 1u : 0u);
    if (s.continues) next_rays[ray] = s.ray;
    const u32 shadow = append({&group_totals[1], &group_bases[1], lane}, &queues[kShadowQueue], s.lit ? 1u : 0u);
    if (s.lit) shadows[shadow] = s.shadow;
    if (kMirrors) {
        const u32 job = append({&group_totals[2], &group_bases[2], lane},
                               &queues[kMirrorCount], s.searches ? 1u : 0u);
        if (s.searches) mirrors.jobs[job] = s.mirror;
    }
}

// Delivers the light of a shadow ray that nothing but panes can hold up any more. The few that may have some to go through go
// to a queue of their own: the others would wait for them.
static void deliver(constant GpuWave& wave, constant StageParams& stage, ShadowRayItem s, u32 i, device Vec3* radiance,
                    device u32* lists, device QueueState& queues) {
    const bool panes = kPanes && may_meet(stage.pane_low, stage.pane_high, s.origin, s.direction, s.t_max);
    if (!panes) add_radiance(radiance, s.path_id, s.radiance);
    if (kPanes) list_ray(lists, kPaneList, wave, queues.pane_count, i, panes);
}

// Shadow rays that surfaces have left, or fog. A path has at most one of either at a time, so radiance[path_id] has a single
// writer. Like intersect(), it leaves those that may meet something that moves to another kernel.
kernel void shadow(constant FrameParams& frame [[buffer(kBufFrame)]],
                   constant GpuWave& wave [[buffer(kBufWave)]],
                   constant StageParams& stage [[buffer(kBufStage)]],
                   device const float* time [[buffer(kBufTime)]],
                   device Vec3* radiance [[buffer(kBufRadiance)]],
                   device const ShadowRayItem* shadows [[buffer(kBufShadows)]],
                   device u32* lists [[buffer(kBufRaysOut)]],
                   device QueueState& queues [[buffer(kBufQueues)]],
                   device atomic_uint* stats [[buffer(kBufStats)]],
                   device const GpuInstance* instances [[buffer(kBufInstances)]],
                   device const Material* materials [[buffer(kBufMaterials)]],
                   device const LightItem* lights [[buffer(kBufLights)]],
                   device const GpuTexture* textures [[buffer(kBufTextures)]],
                   Tlas tlas [[buffer(kBufTlas)]],
                   u32 i [[thread_position_in_grid]]) {
    if (i >= queues.shadow_pending) return;
    const ShadowRayItem s = shadows[i];
    if (s.shutter_t != time[s.path_id]) atomic_fetch_add_explicit(&stats[4], 1u, memory_order_relaxed);
    const World world = {instances, materials, lights, textures, nullptr, nullptr};
    const RayName name = {frame.seed, wave_pixel(wave, s.path_id), wave_sample(wave, s.path_id), stage.shadow_segment};
    if (kStillApart) {
        const Surfaces all = all_surfaces(tlas, stage);
        if (blocked_in(all.still, world, s.origin, s.direction, s.t_max, s.shutter_t, name)) return;
        const bool moving = near_moving(all, s.origin, s.direction, s.t_max);
        list_ray(lists, kMovingShadowList, wave, queues.moving_shadow_count, i, moving);
        if (moving) return;
    } else if (blocked_in(tlas, world, s.origin, s.direction, s.t_max, s.shutter_t, name)) {
        return;
    }
    deliver(wave, stage, s, i, radiance, lists, queues);
}

// The rest of the way of those rays, but for panes.
kernel void shadow_moving(constant FrameParams& frame [[buffer(kBufFrame)]],
                          constant GpuWave& wave [[buffer(kBufWave)]],
                          constant StageParams& stage [[buffer(kBufStage)]],
                          device Vec3* radiance [[buffer(kBufRadiance)]],
                          device const ShadowRayItem* shadows [[buffer(kBufShadows)]],
                          device u32* lists [[buffer(kBufRaysOut)]],
                          device QueueState& queues [[buffer(kBufQueues)]],
                          device const GpuInstance* instances [[buffer(kBufInstances)]],
                          device const Material* materials [[buffer(kBufMaterials)]],
                          device const LightItem* lights [[buffer(kBufLights)]],
                          device const GpuTexture* textures [[buffer(kBufTextures)]],
                          Tlas tlas [[buffer(kBufTlas)]],
                          u32 place [[thread_position_in_grid]]) {
    if (place >= queues.moving_shadow_count) return;
    const u32 i = listed_ray(lists, kMovingShadowList, wave, place);
    const ShadowRayItem s = shadows[i];
    if (blocked_in(tlas, {instances, materials, lights, textures, nullptr, nullptr}, s.origin, s.direction, s.t_max, s.shutter_t,
                   {frame.seed, wave_pixel(wave, s.path_id), wave_sample(wave, s.path_id), stage.shadow_segment}))
        return;
    deliver(wave, stage, s, i, radiance, lists, queues);
}

kernel void prepare_panes(device QueueState& queues [[buffer(kBufQueues)]]) {
    queues.shadow_pending = queues.pane_count;
    queues.pane_groups[0] = (queues.pane_count + kGroupSize - 1) / kGroupSize;
    queues.pane_groups[1] = queues.pane_groups[2] = 1;
    queues.pane_count = 0;
}

// The rest of the way of those rays.
kernel void shadow_panes(constant FrameParams& frame [[buffer(kBufFrame)]],
                         constant GpuWave& wave [[buffer(kBufWave)]],
                         constant StageParams& stage [[buffer(kBufStage)]],
                         device Vec3* radiance [[buffer(kBufRadiance)]],
                         device const ShadowRayItem* shadows [[buffer(kBufShadows)]],
                         device const u32* lists [[buffer(kBufRaysOut)]],
                         device const QueueState& queues [[buffer(kBufQueues)]],
                         device const GpuInstance* instances [[buffer(kBufInstances)]],
                         device const Material* materials [[buffer(kBufMaterials)]],
                         device const LightItem* lights [[buffer(kBufLights)]],
                         device const GpuTexture* textures [[buffer(kBufTextures)]],
                         Tlas tlas [[buffer(kBufTlas)]],
                         u32 i [[thread_position_in_grid]]) {
    if (i >= queues.shadow_pending) return;
    const ShadowRayItem s = shadows[listed_ray(lists, kPaneList, wave, i)];
    const Vec3 visible = pane_transmittance(
        all_surfaces(tlas, stage), {instances, materials, lights, textures, nullptr, nullptr}, s.origin, s.direction, s.t_max, s.shutter_t,
        {frame.seed, wave_pixel(wave, s.path_id), wave_sample(wave, s.path_id), stage.shadow_segment});
    if (!is_black(visible)) add_radiance(radiance, s.path_id, s.radiance * visible);
}

kernel void accumulate(constant GpuWave& wave [[buffer(kBufWave)]],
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
    const u32 pixel = nth_pixel(wave, local_pixel);
    if (wave.first_sample > 0) sum = Vec3(film[pixel]) + sum;  // the first wave starts the film
    film[pixel] = sum;
    if (nans > 0) atomic_fetch_add_explicit(&stats[2], nans, memory_order_relaxed);
    if (infs > 0) atomic_fetch_add_explicit(&stats[3], infs, memory_order_relaxed);
}

// What the first samples of a pixel tell its neighbours, see adaptive.h. Compiled only for that, like the next one.
kernel void measure_pilot(constant GpuWave& wave [[buffer(kBufWave)]],
                          constant float& exposure_scale [[buffer(kBufStage)]],
                          device const Vec3* radiance [[buffer(kBufRadiance)]],
                          device float* pilot [[buffer(kBufPilot)]],
                          u32 local_pixel [[thread_position_in_grid]]) {
    const u32 pixel = wave.first_pixel + local_pixel;
    float sum = wave.first_sample > 0 ? pilot[pixel] : 0.0f;
    for (u32 s = 0; s < wave.sample_count; ++s)
        sum += shown_sample(radiance[local_pixel * wave.sample_count + s], exposure_scale);
    pilot[pixel] = sum;
}

// Turns the sums of the film into means.
kernel void resolve_adaptive(device const u32* counts [[buffer(kBufSampleCounts)]],
                             device Vec3* film [[buffer(kBufFilm)]],
                             u32 pixel [[thread_position_in_grid]]) {
    film[pixel] = Vec3(film[pixel]) / float(counts[pixel]);
}

// The same for what a denoiser needs. Compiled only when that is asked for.
kernel void accumulate_aov(constant GpuWave& wave [[buffer(kBufWave)]],
                           device const SurfaceAov* paths [[buffer(kBufAov)]],
                           device SurfaceAov* film [[buffer(kBufAovFilm)]],
                           device atomic_uint* stats [[buffer(kBufStats)]],
                           u32 local_pixel [[thread_position_in_grid]]) {
    SurfaceAov sum = no_aov();
    u32 nans = 0;
    for (u32 s = 0; s < wave.sample_count; ++s) {
        const SurfaceAov a = paths[local_pixel * wave.sample_count + s];
        if (!is_finite_aov(a)) {
            ++nans;
            continue;
        }
        sum.albedo = sum.albedo + a.albedo;
        sum.normal = sum.normal + a.normal;
    }
    const u32 pixel = nth_pixel(wave, local_pixel);
    if (wave.first_sample > 0) {
        const SurfaceAov before = film[pixel];
        sum.albedo = Vec3(before.albedo) + sum.albedo;
        sum.normal = Vec3(before.normal) + sum.normal;
    }
    film[pixel] = sum;
    if (nans > 0) atomic_fetch_add_explicit(&stats[2], nans, memory_order_relaxed);
}
