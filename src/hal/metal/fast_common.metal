// Helpers shared by the kernels of the fast pipeline: tracing, surfaces, random numbers and light
// selection. Compiled once for each value of SORA_MOTION; without motion every ray sees time 0.
//
// What a scene does not use of textures, holes, glass, environment maps and fog is left out of its kernels.

constant u32 kFeatures [[function_constant(kConstantFeatures)]];
constant bool kTextures = (kFeatures & kFeatureTextures) != 0;
constant bool kCutouts = (kFeatures & kFeatureCutouts) != 0;
constant bool kGlass = (kFeatures & kFeatureGlass) != 0;
constant bool kEnvironmentMap = (kFeatures & kFeatureEnvironmentMap) != 0;
constant bool kFog = (kFeatures & kFeatureFog) != 0;
constant bool kLooks = kFeatures != 0;  // is there a PixelLook for every pixel?
constant bool kVeil = kGlass || kFog;

// --- Random numbers -------------------------------------------------------------------------------

// Decisions at the first hit are stratified over the screen, see sample_2d_screen().
SORA_CONSTANT u32 kDimShutter = 0u;
SORA_CONSTANT u32 kDimLightPick = 1u;
SORA_CONSTANT u32 kDimLightPoint = 2u;
SORA_CONSTANT u32 kDimScatter = 3u;
SORA_CONSTANT u32 kDimLobe = 4u;
SORA_CONSTANT u32 kDimSurfaceTime = 5u;  // these three once per frame, not per sample
SORA_CONSTANT u32 kDimDither = 6u;
SORA_CONSTANT u32 kDimCoverage = 7u;
SORA_CONSTANT u32 kDimVeil = 8u;  // and the next two, once per frame and sample of the veil

static u32 parity_of(metal::uint2 g) { return (g.x + g.y) & 1u; }
static u32 pack_sample(ChainSample s) { return s.index << 1 | s.chain; }
static ChainSample unpack_sample(u32 bits) {
    ChainSample s;
    s.chain = bits & 1u;
    s.index = bits >> 1;
    return s;
}
static ChainSample regular_sample(constant FastParams& f, metal::uint2 g, u32 k) {
    return regular_sample(f.first_sample + k, parity_of(g));
}
static Sample2 screen_sample(constant FastParams& f, metal::uint2 g, ChainSample s, u32 dimension) {
    return sample_2d_chain(f.seed, g.x, g.y, s, f.spp, dimension);
}
static Sample2 frame_sample(constant FastParams& f, metal::uint2 g, u32 dimension) {
    return sample_2d_screen(f.seed, morton_code(g.x, g.y), f.frame, dimension * 4u);
}

// Later decisions scatter over the scene, where neighbouring pixels no longer have much in common.
SORA_CONSTANT u32 kDimFogOnTheWay = 2048u;  // out of the reach of everything else at any depth
static Sample2 path_sample(u32 key, u32 dimension) {
    const UInt3 h = pcg3d(key, dimension, 0x2c1b3c6du);
    Sample2 r;
    r.x = unit_float(h.x);
    r.y = unit_float(h.y);
    return r;
}

// --- Half precision -------------------------------------------------------------------------------

// Half precision ends at 65504. What a single wild sample exceeds of that is lost; NaN and infinity stay
// what they are, so that they can be counted.
static metal::float3 below_half_max(metal::float3 v) {
    return metal::select(v, metal::float3(65504.0f), v > 65504.0f && as_type<metal::uint3>(v) != 0x7f800000u);
}
static metal::half3 to_half(Vec3 v, float scale) {
    return metal::half3(below_half_max(metal::float3(v.x, v.y, v.z) * scale));
}
static half to_half(float v) { return half(below_half_max(metal::float3(v)).x); }
static Vec3 from_half(metal::half3 v, float scale) {
    return vec3(float(v.x) * scale, float(v.y) * scale, float(v.z) * scale);
}

// Samples that a pixel could still use. The sign tells whether the 3 x 3 pixels around show a single surface.
static half pack_needed(float samples, bool one_surface) {
    return as_type<half>(metal::ushort(as_type<metal::ushort>(half(samples)) | (one_surface ? 0u : 0x8000u)));
}
static bool shows_one_surface(half needed) { return (as_type<metal::ushort>(needed) & 0x8000u) == 0u; }

// --- Materials ------------------------------------------------------------------------------------

static Texel sample_texture(constant FastBindings& r, u32 index, Vec2 uv, bool clamp_rows) {
    const GpuTexture texture = r.textures[index];
    const BilinearTap t = bilinear_tap(uv, texture.width, texture.height, clamp_rows);
    return mix_texels(t, texture.texels[t.i00], texture.texels[t.i10], texture.texels[t.i01], texture.texels[t.i11]);
}

static Vec2 surface_uv(device const GpuInstance& in, u32 primitive, float b1, float b2) {
    if (!in.uvs) return vec2(0.0f, 0.0f);
    return Vec2(in.uvs[in.indices[primitive * 3]]) * (1.0f - b1 - b2) +
           Vec2(in.uvs[in.indices[primitive * 3 + 1]]) * b1 + Vec2(in.uvs[in.indices[primitive * 3 + 2]]) * b2;
}

static float surface_coverage(constant FastBindings& r, device const GpuInstance& in, u32 primitive, float b1, float b2) {
    const Material m = r.materials[in.material];
    float alpha = 1.0f;
    if (m.base_color_tex != kNoTexture)
        alpha = sample_texture(r, m.base_color_tex, surface_uv(in, primitive, b1, b2), false).alpha;
    return coverage(m, alpha);
}

static Material textured(constant FastBindings& r, Material m, Vec2 uv) {
    if (m.base_color_tex != kNoTexture) m.base_color = m.base_color * sample_texture(r, m.base_color_tex, uv, false).color;
    if (m.roughness_tex != kNoTexture) m.roughness = m.roughness * sample_texture(r, m.roughness_tex, uv, false).color.y;
    if (m.metallic_tex != kNoTexture) m.metallic = m.metallic * sample_texture(r, m.metallic_tex, uv, false).color.z;
    if (m.emission_tex != kNoTexture) m.emission = m.emission * sample_texture(r, m.emission_tex, uv, false).color;
    return m;
}
static Material material_at(constant FastBindings& r, RayHit hit) {
    device const GpuInstance& in = r.instances[hit.instance];
    const Material m = r.materials[in.material];
    return kTextures ? textured(r, m, surface_uv(in, hit.primitive, hit.b1, hit.b2)) : m;
}

// Radiance from beyond everything.
static Vec3 sky(constant FastParams& f, constant FastBindings& r, Vec3 direction) {
    if (!kEnvironmentMap) return f.environment;
    return f.environment + sample_texture(r, f.environment_tex, equirect_uv(direction), true).color;
}

// Part of the light that passes a segment, in the glass `medium` or outside of any.
static Vec3 transmitted(constant FastParams& f, constant FastBindings& r, u32 medium, Vec3 origin, Vec3 direction,
                        float distance) {
    if (kGlass && medium != 0u) return absorb(r.materials[medium - 1u].absorption, distance);
    return vec3(kFog ? fog_transmittance(f.fog, origin, direction, distance) : 1.0f);
}
constant bool kAirMatters = kGlass || kFog;  // may transmitted() be anything but one?

// --- Rays -----------------------------------------------------------------------------------------

static RayHit trace_closest(Tlas tlas, Vec3 origin, Vec3 direction, float t) {
    const auto h = make_intersector(false).intersect(make_ray(origin, direction, 1e30f), tlas, 0xffu SORA_AT_TIME(t));
    RayHit r;
    const bool hit = h.type == metal::raytracing::intersection_type::triangle;
    r.distance = h.distance;
    r.instance = hit ? h.instance_id : kNoHit;
    r.primitive = hit ? h.primitive_id : 0u;
    r.b1 = hit ? h.triangle_barycentric_coord.x : 0.0f;
    r.b2 = hit ? h.triangle_barycentric_coord.y : 0.0f;
    return r;
}

static bool visible(Tlas tlas, Vec3 origin, Vec3 direction, float distance, float t) {
    return make_intersector(true).intersect(make_ray(origin, direction, distance), tlas, 0xffu SORA_AT_TIME(t)).type ==
           metal::raytracing::intersection_type::none;
}

// What decides whether a ray meets a surface that is only partly there, see hole_random().
struct HoleKey {
    u32 pixel, sample, segment;
    float shift;  // spreads the numbers of rays that have all the rest in common
};
static HoleKey hole_key(u32 pixel, u32 sample, u32 segment) { return {pixel, sample, segment, 0.0f}; }
static bool meets(constant FastParams& f, constant FastBindings& r, HoleKey key, u32 instance, u32 primitive, float b1,
                  float b2) {
    const float u = hole_random(f.seed, key.pixel, key.sample, key.segment, instance, primitive) + key.shift;
    return u - f_floor(u) < surface_coverage(r, r.instances[instance], primitive, b1, b2);
}
// Samples of paths have the numbers of pack_sample(). These rays are none of them.
SORA_CONSTANT u32 kCentreRay = 0xffffffffu;  // the same in all frames, so that the surface of a pixel has a history
SORA_CONSTANT u32 kEdgeRay = 0xc0000000u;    // plus the number of the frame
SORA_CONSTANT u32 kVeilRay = 0xe0000000u;    // plus that of the sample

#if !SORA_MOTION
// Looks at every surface that a ray may meet, in no particular order, and keeps those that are there.
typedef metal::raytracing::intersection_query<metal::raytracing::triangle_data, metal::raytracing::instancing> Query;
static void look_for(thread Query& q, Tlas tlas, Vec3 origin, Vec3 direction, float t_max) {
    metal::raytracing::intersection_params params;
    params.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    params.force_opacity(metal::raytracing::forced_opacity::non_opaque);
    q.reset(make_ray(origin, direction, t_max), tlas, 0xffu, params);
}
static bool candidate_is_there(constant FastParams& f, constant FastBindings& r, thread Query& q, HoleKey key) {
    const metal::float2 b = q.get_candidate_triangle_barycentric_coord();
    return meets(f, r, key, q.get_candidate_instance_id(), q.get_candidate_primitive_id(), b.x, b.y);
}
#endif

// The same rays in scenes with holes. One that finds a hole starts over behind it. Where only the visibility counts, a
// single query that skips the holes is faster, but there is none for scenes that move.
static RayHit trace_closest(constant FastParams& f, constant FastBindings& r, Tlas tlas, Vec3 origin, Vec3 direction,
                            float t, HoleKey key) {
    if (!kCutouts) return trace_closest(tlas, origin, direction, t);
    metal::raytracing::ray ray = make_ray(origin, direction, 1e30f);
    RayHit hit;
    for (;;) {
        const auto h = make_intersector(false).intersect(ray, tlas, 0xffu SORA_AT_TIME(t));
        hit.distance = h.distance;
        hit.instance = kNoHit;
        hit.primitive = 0u;
        hit.b1 = hit.b2 = 0.0f;
        if (h.type != metal::raytracing::intersection_type::triangle) return hit;
        hit.instance = h.instance_id;
        hit.primitive = h.primitive_id;
        hit.b1 = h.triangle_barycentric_coord.x;
        hit.b2 = h.triangle_barycentric_coord.y;
        if (meets(f, r, key, hit.instance, hit.primitive, hit.b1, hit.b2)) return hit;
        ray.min_distance = behind_hole(hit.distance);
    }
}
static bool visible(constant FastParams& f, constant FastBindings& r, Tlas tlas, Vec3 origin, Vec3 direction,
                    float distance, float t, HoleKey key) {
    if (!kCutouts) return visible(tlas, origin, direction, distance, t);
#if !SORA_MOTION
    Query q;
    look_for(q, tlas, origin, direction, distance);
    while (q.next())
        if (candidate_is_there(f, r, q, key)) return false;
    return true;
#else
    metal::raytracing::ray ray = make_ray(origin, direction, distance);
    for (;;) {
        const auto h = make_intersector(false).intersect(ray, tlas, 0xffu SORA_AT_TIME(t));
        if (h.type != metal::raytracing::intersection_type::triangle) return true;
        if (meets(f, r, key, h.instance_id, h.primitive_id, h.triangle_barycentric_coord.x, h.triangle_barycentric_coord.y))
            return false;
        ray.min_distance = behind_hole(h.distance);
    }
#endif
}

// --- Surfaces -------------------------------------------------------------------------------------

static Affine transform_at(device const GpuInstance& in, float t) {
#if SORA_MOTION
    return lerp(Affine(in.open), Affine(in.close), t);
#else
    return in.open;
#endif
}

static bool moves(device const GpuInstance& in) {
#if SORA_MOTION
    return !(Affine(in.open) == Affine(in.close));
#else
    return false;
#endif
}

struct Surface {
    Vec3 position;
    Vec3 ng, ns;  // towards the viewer
    Vec3 object_position;
    float cos_front;    // cosine on the emitting side; not positive when seen from behind
    float double_area;  // of the triangle in world space
    u32 material;
    u32 first_light;
};

static Surface surface_at(constant FastBindings& r, RayHit hit, Vec3 wo, float t) {
    device const GpuInstance& in = r.instances[hit.instance];
    const Affine m = transform_at(in, t);
    const u32 i0 = in.indices[hit.primitive * 3], i1 = in.indices[hit.primitive * 3 + 1],
              i2 = in.indices[hit.primitive * 3 + 2];
    const Vec3 p0 = in.positions[i0], p1 = in.positions[i1], p2 = in.positions[i2];
    const float b0 = 1.0f - hit.b1 - hit.b2;
    Surface s;
    s.object_position = p0 * b0 + p1 * hit.b1 + p2 * hit.b2;
    s.position = transform_point(m, s.object_position);
    const Vec3 area_normal = cross(transform_vector(m, p1 - p0), transform_vector(m, p2 - p0));
    s.double_area = length(area_normal);
    const Vec3 ng = area_normal / s.double_area;
    Vec3 ns = ng;
    if (in.normals) {
        const Vec3 n0 = in.normals[i0], n1 = in.normals[i1], n2 = in.normals[i2];
        ns = normalize(transform_normal(m, n0 * b0 + n1 * hit.b1 + n2 * hit.b2));
    }
    const SurfaceNormals n = orient_normals(ng, ns, wo);
    s.ng = n.geometric;
    s.ns = n.shading;
    s.cos_front = dot(ng, wo);
    s.material = in.material;
    s.first_light = in.first_light;
    return s;
}

// Solid-angle density with which one light candidate would have chosen the emitter just hit.
static float light_pdf_of_hit(constant FastBindings& r, Surface s, RayHit hit) {
    const float pick = r.light_items[s.first_light + hit.primitive].pick_pdf;
    return area_to_solid_angle(pick * 2.0f / s.double_area, hit.distance * hit.distance, s.cos_front);
}

static bool scatters(Material m) {
    return m.metallic > 0.0f || m.specular > 0.0f || !is_black(m.base_color) || (kGlass && m.transmission > 0.0f);
}

static u32 instance_of(SurfacePoint s) { return s.instance & ~(kGlass ? kSeenFromFront | kThroughGlass : kSeenFromFront); }
static bool through_glass(SurfacePoint s) { return kGlass && s.depth > 0.0f && (s.instance & kThroughGlass) != 0u; }

// The surface at the centre of a pixel, unpacked. Without textures all pixels of one instance share its material.
static Material material_of(constant FastBindings& r, SurfacePoint s, device const PixelLook* looks, u32 pixel) {
    Material m = r.materials[r.instances[instance_of(s)].material];
    if (kTextures) {
        m.base_color = from_half(looks[pixel].base_color, 1.0f);
        m.roughness = float(looks[pixel].roughness);
        if (m.metallic_tex != kNoTexture) m.metallic = float(looks[pixel].events_metallic >> 8) / 255.0f;
    }
    return m;
}
static Material material_of(constant FastBindings& r, SurfacePoint s, u32 pixel) {
    return material_of(r, s, r.looks, pixel);
}
// Position of a surface point that a pixel centre shows, relative to the camera.
static Vec3 view_position(CameraBasis c, constant FastParams& f, metal::int2 g, float depth) {
    const float u = 2.0f * (float(g.x) + 0.5f) / float(f.width) - 1.0f;
    const float v = 1.0f - 2.0f * (float(g.y) + 0.5f) / float(f.height);
    return (c.forward + c.right * u + c.up * v) * depth;
}
// The same positions measured along a normal, for the pixels around g: what the pixel g + (x, y) shows at `depth` lies
// at depth * (centre + right * x + down * y). Comparing planes this way takes no vectors, only the normal of g.
struct ViewAlong {
    float centre, right, down;
};
static ViewAlong view_along(CameraBasis c, constant FastParams& f, metal::int2 g, Vec3 normal) {
    return {dot(normal, view_position(c, f, g, 1.0f)), dot(normal, c.right) * 2.0f / float(f.width),
            dot(normal, c.up) * -2.0f / float(f.height)};
}
static float distance_along(ViewAlong v, float x, float y, float depth) {
    return depth * (v.centre + v.right * x + v.down * y);
}

// The same for whatever a pixel shows, also through glass.
static Vec3 seen_position(CameraBasis c, constant FastParams& f, device const SeenPoint* points, metal::int2 g,
                          SurfacePoint s) {
    if (through_glass(s)) return Vec3(points[u32(g.y) * f.width + u32(g.x)].position) - c.position;
    return view_position(c, f, g, s.depth);
}
// Direction from the surface of a pixel to where it is seen from.
static Vec3 direction_to_eye(constant FastParams& f, constant FastBindings& r, metal::int2 g, SurfacePoint s) {
    if (through_glass(s)) return unpack_normal(r.points[u32(g.y) * f.width + u32(g.x)].to_eye);
    return normalize(-view_position(f.camera, f, g, 1.0f));
}

static ShadingPoint stored_point(CameraBasis c, constant FastParams& f, device const SeenPoint* points, metal::uint2 g,
                                 SurfacePoint s, Material m) {
    if (through_glass(s)) {
        const SeenPoint p = points[g.y * f.width + g.x];
        return shading_point(p.position, unpack_normal(s.geometric_normal), unpack_normal(s.shading_normal),
                             unpack_normal(p.to_eye), m);
    }
    const Vec3 view = view_position(c, f, metal::int2(g), s.depth);
    return shading_point(c.position + view, unpack_normal(s.geometric_normal), unpack_normal(s.shading_normal),
                         normalize(-view), m);
}

// Does `other`, seen at q, show the surface that is known as `s` at p? `instance` is what the other
// surface should be called, which differs between frames.
static bool same_surface(Vec3 p, SurfacePoint s, float depth, Vec3 q, SurfacePoint other, u32 instance) {
    if (other.depth <= 0.0f || other.instance != instance) return false;
    return on_same_plane(p, unpack_normal(s.geometric_normal), q, depth, 0.01f) &&
           dot(unpack_normal(s.shading_normal), unpack_normal(other.shading_normal)) > 0.9f;
}

// The four pixels around a film position and their weights in a bilinear interpolation.
struct Footprint {
    int x0, y0;
    float fx, fy;
};
static Footprint footprint(float x, float y) {
    Footprint p;
    p.x0 = int(f_floor(x - 0.5f));
    p.y0 = int(f_floor(y - 0.5f));
    p.fx = x - 0.5f - float(p.x0);
    p.fy = y - 0.5f - float(p.y0);
    return p;
}
static metal::int2 tap(Footprint p, u32 k) { return metal::int2(p.x0 + int(k & 1u), p.y0 + int(k >> 1)); }
static float tap_weight(Footprint p, u32 k) {
    return ((k & 1u) != 0u ? p.fx : 1.0f - p.fx) * ((k >> 1) != 0u ? p.fy : 1.0f - p.fy);
}
// Those of them that show the surface which is at `old` in the previous frame, one bit each.
static u32 matching_taps(constant FastParams& f, constant FastBindings& r, float x, float y, Vec3 old, float depth,
                         SurfacePoint s, u32 instance) {
    const Footprint p = footprint(x, y);
    const Vec3 geometric = unpack_normal(s.geometric_normal), shading = unpack_normal(s.shading_normal);
    const ViewAlong along = view_along(f.previous_camera, f, metal::int2(p.x0, p.y0), geometric);
    const float place = dot(geometric, old - f.previous_camera.position);
    float total = 0.0f;
    u32 taps = 0u;
    for (u32 k = 0; k < 4u; ++k) {
        const metal::int2 q = tap(p, k);
        if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
        const SurfacePoint other = r.previous_surfaces[u32(q.y) * f.width + u32(q.x)];
        // As in same_surface().
        if (other.depth <= 0.0f || other.instance != instance ||
            f_abs(distance_along(along, float(k & 1u), float(k >> 1), other.depth) - place) > 0.01f * depth)
            continue;
        if (other.shading_normal != s.shading_normal && dot(shading, unpack_normal(other.shading_normal)) <= 0.9f)
            continue;
        taps |= 1u << k;
        total += tap_weight(p, k);
    }
    return total > 1e-3f ? taps : 0u;
}
// The same for a surface that is seen through glass, where pixels say nothing of places.
static u32 matching_points(constant FastParams& f, constant FastBindings& r, float x, float y, Vec3 old, float depth,
                           SurfacePoint s, u32 instance) {
    const Footprint p = footprint(x, y);
    float total = 0.0f;
    u32 taps = 0u;
    for (u32 k = 0; k < 4u; ++k) {
        const metal::int2 q = tap(p, k);
        if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
        const u32 index = u32(q.y) * f.width + u32(q.x);
        const SurfacePoint other = r.previous_surfaces[index];
        if (other.depth <= 0.0f || other.instance != instance ||
            length(Vec3(r.previous_points[index].position) - old) > 0.02f * depth ||
            dot(unpack_normal(s.shading_normal), unpack_normal(other.shading_normal)) <= 0.9f)
            continue;
        taps |= 1u << k;
        total += tap_weight(p, k);
    }
    return total > 1e-3f ? taps : 0u;
}
// The one with the largest weight among `taps`, which are not empty.
static u32 nearest_tap(constant FastParams& f, float x, float y, u32 taps) {
    const Footprint p = footprint(x, y);
    float best = -1.0f;
    u32 pixel = 0u;
    for (u32 k = 0; k < 4u; ++k) {
        if ((taps & (1u << k)) == 0u || tap_weight(p, k) <= best) continue;
        best = tap_weight(p, k);
        pixel = u32(tap(p, k).y) * f.width + u32(tap(p, k).x);
    }
    return pixel;
}

// Time of one path. On a surface that stands still every sample has its own, so that the noise of
// moving shadows differs between the chains; on a moving one it is the time of the primary hit.
static float path_time(constant FastParams& f, constant FastBindings& r, metal::uint2 g, ChainSample s) {
#if SORA_MOTION
    const float t = r.tracks[g.y * f.width + g.x].shutter_t;
    return t == kAnyTime ? screen_sample(f, g, s, kDimShutter).x : t;
#else
    return 0.0f;
#endif
}

// --- Lights ---------------------------------------------------------------------------------------

static LightTriangle light_at(constant FastBindings& r, u32 index, float t) {
    LightTriangle l = r.lights[index];
#if SORA_MOTION
    const LightMotion m = r.light_motion[index];
    l.v0 = l.v0 + m.v0 * t;
    l.edge1 = l.edge1 + m.edge1 * t;
    l.edge2 = l.edge2 + m.edge2 * t;
    l.area_normal = triangle_area_normal(l.edge1, l.edge2);
#endif
    return l;
}

// The same light as it shines at one of its points: with its texture, and on average over the rays that find a hole.
static LightTriangle light_at(constant FastBindings& r, u32 index, float t, float b1, float b2) {
    LightTriangle l = light_at(r, index, t);
    if (kTextures || kCutouts) {
        const LightItem item = r.light_items[index];
        device const GpuInstance& in = r.instances[item.instance];
        const u32 texture = r.materials[in.material].emission_tex;
        if (kTextures && texture != kNoTexture)
            l.emission = l.emission * sample_texture(r, texture, surface_uv(in, item.primitive, b1, b2), false).color;
        if (kCutouts) l.emission = l.emission * surface_coverage(r, in, item.primitive, b1, b2);
    }
    return l;
}
// Is a light the same all over? Only the outlines of such lights are drawn, see mark_outline().
static bool is_plain_light(constant FastBindings& r, u32 instance) {
    device const Material& m = r.materials[r.instances[instance].material];
    return !(kTextures && m.emission_tex != kNoTexture) &&
           !(kCutouts && (m.opacity < 1.0f || m.alpha_cutoff > 0.0f || m.base_color_tex != kNoTexture));
}

struct LightChoice {
    u32 light;  // kNoLight when no candidate contributes
    float b1, b2;
    float target;
    float weight;  // W
};

// Resampled importance sampling: draws `count` candidates by power, stratified over the alias table,
// and keeps one with probability proportional to its unshadowed contribution at x.
static LightChoice choose_light(constant FastParams& f, constant FastBindings& r, ShadingPoint x, u32 count,
                                float share, Sample2 pick, Sample2 point, float t) {
    LightChoice best;
    best.light = kNoLight;
    best.b1 = best.b2 = best.target = best.weight = 0.0f;
    if (f.light_count == 0) return best;
    Selection s = begin_selection(pick.y);
    const TargetPoint at = target_point(x);
    for (u32 i = 0; i < count; ++i) {
        const LightSlot slot = light_slot((float(i) + pick.x) / float(count), f.light_count);
        const AliasEntry entry = r.light_table[slot.index];
        const u32 index = slot.fraction < entry.threshold ? slot.index : entry.alias;
        const Sample2 b = sample_triangle(rotate_r2(point, i));
        const LightTriangle l = light_at(r, index, t, b.x, b.y);
        const float target = light_target(at, l, b.x, b.y, share);
        s = select(s, target / (l.pick_pdf * float(count)));
        if (s.taken) {
            best.light = index;
            best.b1 = b.x;
            best.b2 = b.y;
            best.target = target;
        }
    }
    best.weight = contribution_weight(s.sum, best.target);
    return best;
}

// --- Fog --------------------------------------------------------------------------------------------

// One estimate of the light that a segment of length `end` scatters from lights towards its start, for fog that scatters
// all that it takes out of a ray. As in choose_light(), one of `count` candidates is traced. Each is a point on a light
// and one on the segment.
static Vec3 fog_light(constant FastParams& f, constant FastBindings& r, Tlas tlas, Vec3 origin, Vec3 direction, float end,
                      float t, u32 count, Sample2 pick, Sample2 point, float along, HoleKey key,
                      thread u32& shadow_rays) {
    const Fog fog = f.fog;
    Selection s = begin_selection(pick.y);
    Vec3 value = vec3(0.0f), place = vec3(0.0f), to_light = vec3(0.0f, 1.0f, 0.0f);
    float target = 0.0f, reached = 0.0f;
    for (u32 i = 0; i < count; ++i) {
        const LightSlot slot = light_slot((float(i) + pick.x) / float(count), f.light_count);
        const AliasEntry entry = r.light_table[slot.index];
        const u32 index = slot.fraction < entry.threshold ? slot.index : entry.alias;
        const Sample2 b = sample_triangle(rotate_r2(point, i));
        const LightTriangle l = light_at(r, index, t, b.x, b.y);
        const Vec3 light = l.v0 + l.edge1 * b.x + l.edge2 * b.y;
        const DistanceSample d = sample_equiangular(origin, direction, end, light, fraction(along + float(i) * 0.61803399f));
        if (!(d.pdf > 0.0f)) continue;
        const Vec3 p = origin + direction * d.distance, way = light - p;
        const float distance2 = dot(way, way), distance = f_sqrt(distance2);
        const float facing = -dot(l.area_normal, way) / distance;  // area times cosine
        if (!(facing > 0.0f)) continue;
        const Vec3 v = l.emission * (fog_density(fog, p.y) * phase_hg(fog.anisotropy_g, dot(direction, way) / distance) *
                                     facing / distance2);
        const float weight = luminance(v);
        s = select(s, weight / (l.pick_pdf * d.pdf * float(count)));
        if (s.taken) {
            value = v;
            target = weight;
            place = p;
            to_light = way;
            reached = d.distance;
        }
    }
    if (!(target > 0.0f)) return vec3(0.0f);
    const float distance = length(to_light);
    const Vec3 wi = to_light / distance;
    value = value * (contribution_weight(s.sum, target) * fog_transmittance(fog, origin, direction, reached) *
                     fog_transmittance(fog, place, wi, distance));
    if (is_black(value)) return vec3(0.0f);
    ++shadow_rays;
    return visible(f, r, tlas, place, wi, distance, t, key) ? value : vec3(0.0f);
}

// All that the fog along a segment of a path adds to it. `event` counts the scattering events before. Only some of the paths
// look for lamps: this light is faint compared with what the surfaces send, but costs as much to find.
static Vec3 fog_on_the_way(constant FastParams& f, constant FastBindings& r, Tlas tlas, Vec3 origin, Vec3 direction,
                           float end, float t, u32 event, u32 key, HoleKey hole, thread u32& shadow_rays) {
    if (event >= f.max_bounces) return vec3(0.0f);
    Vec3 light = f.fog.inscatter_radiance * (1.0f - fog_transmittance(f.fog, origin, direction, end));
    const u32 dim = kDimFogOnTheWay + event * 3u;
    const Sample2 choice = path_sample(key, dim + 2u);
    if (f.light_count > 0u && choice.y < kFogShare) {
        hole.segment = fog_segment(event, 0u);
        light = light + fog_light(f, r, tlas, origin, direction, end, t, kFogCandidatesLater, path_sample(key, dim),
                                  path_sample(key, dim + 1u), choice.x, hole, shadow_rays) *
                            (1.0f / kFogShare);
    }
    return light * f.fog.scatter_albedo;
}

// --- What a ray from the camera shows ---------------------------------------------------------------

// A way that light may also have taken: the other one at a piece of glass, or all that lies beyond kGlassEvents.
struct Branch {
    Vec3 origin, direction, throughput;
    u32 medium, event;
    float distance;  // from the camera
    RayHit hit;  // if it starts on a surface that is glass in part only, `origin` and `direction` lead there
    bool on_surface;
};
struct Sight {
    RayHit hit;  // of the last ray, kNoHit if there is nothing to be lit
    Surface surface;
    Material material;
    Vec3 origin, direction;  // of the last ray
    Vec3 weight;             // part of the light of the surface that comes back to the camera
    Vec3 shown;              // see PixelLook
    float distance;          // all the way
    u32 medium;              // around the surface
    u32 glass, events;
    Vec3 first_object_position;  // of the glass that is met first
    u32 first_instance;
};

// The material on average over a pixel, which there is no smaller version of the textures for. `spread` is the width and
// the height of a pixel at the surface, across the ray.
static Material average_material(constant FastBindings& r, RayHit hit, Surface s, Vec3 direction, Vec3 spread_x,
                                 Vec3 spread_y, float t) {
    device const GpuInstance& in = r.instances[hit.instance];
    Material m = r.materials[in.material];
    if (!in.uvs) return textured(r, m, vec2(0.0f, 0.0f));
    metal::float2 texels(0.0f);
    for (u32 texture : {m.base_color_tex, m.roughness_tex, m.metallic_tex, m.emission_tex})
        if (texture != kNoTexture)
            texels = metal::max(texels, metal::float2(r.textures[texture].width, r.textures[texture].height));
    const Vec2 centre = surface_uv(in, hit.primitive, hit.b1, hit.b2);
    if (texels.x == 0.0f) return m;
    const Affine at = transform_at(in, t);
    const u32 i0 = in.indices[hit.primitive * 3], i1 = in.indices[hit.primitive * 3 + 1],
              i2 = in.indices[hit.primitive * 3 + 2];
    const Vec3 p0 = in.positions[i0];
    const Vec3 e1 = transform_vector(at, Vec3(in.positions[i1]) - p0), e2 = transform_vector(at, Vec3(in.positions[i2]) - p0);
    const Vec3 n = cross(e1, e2);
    const Vec2 uv0 = Vec2(in.uvs[i0]) * -1.0f, uv1 = Vec2(in.uvs[i1]) + uv0, uv2 = Vec2(in.uvs[i2]) + uv0;
    const float n2 = dot(n, n), slope = dot(n, direction);
    Vec2 steps[2];
    u32 counts[2];
    for (u32 k = 0; k < 2u; ++k) {
        Vec3 d = k == 0u ? spread_x : spread_y;
        if (slope * slope > 1e-6f * n2) d = d - direction * (dot(n, d) / slope);  // onto the triangle
        steps[k] = uv1 * (dot(cross(d, e2), n) / n2) + uv2 * (dot(cross(e1, d), n) / n2);
        const float covered = f_max(f_abs(steps[k].x) * texels.x, f_abs(steps[k].y) * texels.y);
        counts[k] = u32(f_clamp(metal::ceil(covered), 1.0f, kPixelTexels));  // one for whatever is not a number
    }
    Vec3 color = vec3(0.0f), emission = vec3(0.0f);
    float roughness = 0.0f, metallic = 0.0f, solid = 0.0f;
    for (u32 j = 0; j < counts[1]; ++j)
        for (u32 i = 0; i < counts[0]; ++i) {
            const Vec2 uv = centre + steps[0] * ((float(i) + 0.5f) / float(counts[0]) - 0.5f) +
                            steps[1] * ((float(j) + 0.5f) / float(counts[1]) - 0.5f);
            // What is not there has no colour.
            float there = 1.0f;
            if (m.base_color_tex != kNoTexture) {
                const Texel texel = sample_texture(r, m.base_color_tex, uv, false);
                if (kCutouts) there = coverage(m, texel.alpha);
                color = color + texel.color * there;
            }
            if (m.roughness_tex != kNoTexture)
                roughness += sample_texture(r, m.roughness_tex, uv, false).color.y * there;
            if (m.metallic_tex != kNoTexture)
                metallic += sample_texture(r, m.metallic_tex, uv, false).color.z * there;
            if (m.emission_tex != kNoTexture)
                emission = emission + sample_texture(r, m.emission_tex, uv, false).color * there;
            solid += there;
        }
    if (!(solid > 0.0f)) return textured(r, m, centre);
    if (m.base_color_tex != kNoTexture) m.base_color = m.base_color * color / solid;
    if (m.roughness_tex != kNoTexture) m.roughness = m.roughness * (roughness / solid);
    if (m.metallic_tex != kNoTexture) m.metallic = m.metallic * (metallic / solid);
    if (m.emission_tex != kNoTexture) m.emission = m.emission * emission / solid;
    return m;
}

// Follows a ray from the camera to the surface that is seen at its end. `centre` tells that it stands for a whole pixel.
// `branches` has two functions: add() gets the other ways that light may take at glass, and segment() every part of the way
// that leads through fog.
template <class Branches>
static Sight look_along(constant FastParams& f, constant FastBindings& r, Tlas tlas, Vec3 direction, float t, bool centre,
                        HoleKey key, thread Branches& branches) {
    Sight s;
    s.origin = f.camera.position;
    s.direction = direction;
    s.weight = vec3(1.0f);
    s.shown = vec3(0.0f);
    s.distance = 0.0f;
    s.medium = s.glass = s.events = 0u;
    s.first_object_position = vec3(0.0f);
    s.first_instance = kNoHit;
    for (;;) {
        key.segment = path_segment(s.events);
        s.hit = trace_closest(f, r, tlas, s.origin, s.direction, t, key);
        const float end = s.hit.instance == kNoHit ? 1e30f : s.hit.distance;
        if (kFog && !(kGlass && s.medium != 0u)) {
            branches.segment(s.origin, s.direction, end, s.weight, s.events);
            const float passed = fog_transmittance(f.fog, s.origin, s.direction, end);
            if (s.events < f.max_bounces)
                s.shown = s.shown + s.weight * f.fog.scatter_albedo * f.fog.inscatter_radiance * (1.0f - passed);
            s.weight = s.weight * passed;
        }
        if (s.hit.instance == kNoHit) {
            s.shown = s.shown + s.weight * sky(f, r, s.direction);
            s.weight = vec3(0.0f);
            return s;
        }
        if (kGlass && s.medium != 0u) s.weight = s.weight * transmitted(f, r, s.medium, s.origin, s.direction, end);
        s.distance += end;
        const Vec3 wo = -s.direction;
        s.surface = surface_at(r, s.hit, wo, t);
        if (kTextures && centre) {
            const float depth = s.distance * dot(direction, f.camera.forward);
            s.material = average_material(r, s.hit, s.surface, s.direction, f.camera.right * (2.0f * depth / float(f.width)),
                                          f.camera.up * (2.0f * depth / float(f.height)), t);
        } else {
            s.material = material_at(r, s.hit);
        }
        if (s.surface.cos_front > 0.0f) s.shown = s.shown + s.weight * s.material.emission;
        if (!kGlass || s.material.transmission <= 0.0f) return s;
        if (s.events >= f.max_bounces) {
            s.weight = vec3(0.0f);
            return s;
        }

        if (s.first_instance == kNoHit) {
            s.first_instance = s.hit.instance;
            s.first_object_position = s.surface.object_position;
        }
        const bool front = s.surface.cos_front > 0.0f;
        const float eta = front ? 1.0f / s.material.ior : s.material.ior, clear = s.material.transmission;
        const GlassSample back = sample_glass(s.surface.ng, s.surface.ns, wo, eta, 0.0f),
                          on = sample_glass(s.surface.ng, s.surface.ns, wo, eta, 1.0f);
        const float mirrored =
            on.refracted ? fresnel_refraction(f_min(dot(s.surface.ns, wo), 1.0f), eta).reflectance : 1.0f;
        Branch reflected, refracted;
        reflected.hit = refracted.hit = s.hit;
        reflected.on_surface = refracted.on_surface = false;
        reflected.distance = refracted.distance = s.distance;
        reflected.event = refracted.event = s.events + 1u;
        reflected.origin = offset_origin(s.surface.position, s.surface.ng);
        reflected.direction = back.wi;
        reflected.throughput = s.weight * (clear * mirrored);
        reflected.medium = s.medium;
        refracted.origin = offset_origin(s.surface.position, -s.surface.ng);
        refracted.direction = on.wi;
        refracted.throughput = s.weight * s.material.base_color * (clear * (1.0f - mirrored));
        refracted.medium = front ? s.surface.material + 1u : 0u;
        s.glass = pcg3d(s.glass, s.hit.instance, mirrored > 0.5f ? 1u : 0u).x | 1u;
        if (clear < 0.5f) {  // more of a surface than of a window
            branches.add(reflected);
            branches.add(refracted);
            s.weight = s.weight * (1.0f - clear);
            return s;
        }
        if (clear < 1.0f) {
            Branch rest = reflected;
            rest.on_surface = true;
            rest.event = s.events;
            rest.origin = s.origin;
            rest.direction = s.direction;
            rest.throughput = s.weight * (1.0f - clear);
            rest.medium = s.medium;
            branches.add(rest);
        }
        const Branch next = mirrored > 0.5f ? reflected : refracted;
        branches.add(mirrored > 0.5f ? refracted : reflected);
        ++s.events;
        if (s.events >= kGlassEvents) {
            branches.add(next);
            s.hit.instance = kNoHit;
            s.weight = vec3(0.0f);
            return s;
        }
        s.origin = next.origin;
        s.direction = next.direction;
        s.weight = next.throughput;
        s.medium = next.medium;
    }
}
struct NoBranches {
    void add(Branch) thread {}
    void segment(Vec3, Vec3, float, Vec3, u32) thread {}
};
