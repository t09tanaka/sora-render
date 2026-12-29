// Helpers shared by the kernels of the fast pipeline: tracing, surfaces, random numbers and light
// selection. Compiled once for each value of SORA_MOTION; without motion every ray sees time 0.
//
// What a scene does not use of textures, holes, glass, environment maps, fog, normal maps, the sun, spots and materials
// that the camera does not see is left out of its kernels.

constant u32 kFeatures [[function_constant(kConstantFeatures)]];
constant bool kTextures = (kFeatures & kFeatureTextures) != 0;
constant bool kCutouts = (kFeatures & kFeatureCutouts) != 0;
constant bool kGlass = (kFeatures & kFeatureGlass) != 0;
constant bool kEnvironmentMap = (kFeatures & kFeatureEnvironmentMap) != 0;
constant bool kFog = (kFeatures & kFeatureFog) != 0;
// Only the second build has code for these, see fast_studio.metal.
#if SORA_STUDIO
constant bool kNormalMaps = (kFeatures & kFeatureNormalMaps) != 0;
constant bool kSun = (kFeatures & kFeatureSun) != 0;
constant bool kSpots = (kFeatures & kFeatureSpots) != 0;
constant bool kHidden = (kFeatures & kFeatureHidden) != 0;
#else
constant bool kNormalMaps = false;
constant bool kSun = false;
constant bool kSpots = false;
constant bool kHidden = false;
#endif
constant bool kLooks = kFeatures != 0;  // is there a PixelLook for every pixel?
constant bool kVeil = kGlass || kFog;

// How surfaces reflect light: by brdf.h alone, or in the third build with the layers of layered_point.h.
#if SORA_LAYERS
typedef LayeredPoint FastPoint;
typedef LayeredTarget FastTarget;
static FastPoint fast_point(Vec3 position, Vec3 ng, Vec3 ns, Vec3 wo, Material m) { return layered_point(position, ng, ns, wo, m); }
static Vec3 diffuse_color(Material m) { return layered_diffuse_color(m); }
static float diffuse_part(Material m, float cos_o) { return layered_diffuse_transmission(m, cos_o); }
static Vec3 specular_part(Material m, float cos_o) { return layered_specular_albedo(m, cos_o); }
static float filter_roughness(Material m, float cos_o) { return layered_roughness(m, cos_o); }
static bool is_glossy(Material m) { return m.metallic > 0.0f || m.specular > 0.0f || has_layer(m); }
#else
typedef ShadingPoint FastPoint;
typedef TargetPoint FastTarget;
static FastPoint fast_point(Vec3 position, Vec3 ng, Vec3 ns, Vec3 wo, Material m) { return shading_point(position, ng, ns, wo, m); }
static Vec3 diffuse_color(Material m) { return m.base_color; }
static float diffuse_part(Material m, float cos_o) { return diffuse_transmission(m, cos_o); }
static Vec3 specular_part(Material m, float cos_o) { return specular_albedo(m, cos_o); }
static float filter_roughness(Material m, float) { return m.roughness; }
static bool is_glossy(Material m) { return m.metallic > 0.0f || m.specular > 0.0f; }
static BrdfPoint without_diffuse(BrdfPoint b) {
    b.diffuse = 0.0f;
    b.p_spec = 1.0f;
    return b;
}
#endif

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
SORA_CONSTANT u32 kDimSun = 11u;  // the point on the sun for the light sample at the first hit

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
SORA_CONSTANT u32 kDimSunLater = 1u << 20;  // lamp or sun, and the point on the sun, after the first hit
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

static float surface_coverage(constant FastBindings& r, device const GpuInstance& in, u32 primitive, float b1, float b2) {
    const Material m = r.materials[in.material];
    float alpha = 1.0f;
    if (m.base_color_tex != kNoTexture)
        alpha = surface_alpha(r.textures, m.base_color_tex, in, primitive, b1, b2);
    return coverage(m, alpha);
}

static Affine transform_at(device const GpuInstance& in, float t);

struct Surface {
    Vec3 position;
    Vec3 ng, ns;  // towards the viewer
    Vec3 object_position;
    float cos_front;    // cosine on the emitting side; not positive when seen from behind
    float double_area;  // of the triangle in world space
    u32 material;
    u32 first_light;
};

// What a surface shows to a ray from `direction` whose cone is `width` wide there. `first` says that it comes from the
// camera, whose rays share their light with no light samples. A normal map bends the shading normal of `s`, and widens
// the highlights where its normals are too small to be seen.
static Material material_at(constant FastBindings& r, RayHit hit, thread Surface& s, Vec3 direction, float width, float t,
                            bool first) {
    device const GpuInstance& in = r.instances[hit.instance];
    const Material m = r.materials[in.material];
    if (!kTextures) return m;
    const Vec2 uv = surface_uv(in, hit.primitive, hit.b1, hit.b2);
    TextureFootprint footprint = no_footprint();
    TriangleMap map = {};
    if (in.uvs) {
        const Affine at = transform_at(in, t);
        const Vec3 p0 = in.positions[in.indices[hit.primitive * 3]];
        const Vec3 e1 = transform_vector(at, Vec3(in.positions[in.indices[hit.primitive * 3 + 1]]) - p0),
                   e2 = transform_vector(at, Vec3(in.positions[in.indices[hit.primitive * 3 + 2]]) - p0);
        map = triangle_map(in, hit.primitive, e1, e2);
        footprint = cone_footprint(map, direction, width, first, -1.0f);
    }
    const GpuImages images = {r.textures};
    const Material seen = textured(images, m, uv, footprint, first);
    if (m.normal_tex == kNoTexture) return seen;
    const NormalSample n = sample_normals(images.image(m.normal_tex), uv, footprint);
    if (kNormalMaps && in.uvs)
        s.ns = mapped_normal(s.ng, s.ns, -direction, surface_tangents(map.edge1, map.edge2, map.uv1, map.uv2), n.value,
                             m.normal_strength);
    return with_spread(seen, n.spread);
}

// Radiance from beyond everything, without the sun, which light samples aim at.
static Vec3 sky(constant FastParams& f, constant FastBindings& r, Vec3 direction) {
    if (!kEnvironmentMap) return f.environment;
    return f.environment + sample_texture(r.textures, f.environment_tex, equirect_uv(direction), true).color;
}

// --- Sun ------------------------------------------------------------------------------------------

SORA_CONSTANT float kSunDistance = 1e9f;  // where shadow rays towards the sun end, as far as its square still fits
SORA_CONSTANT u32 kSunSegment = 7u;       // of hole_random() at the first hit: the last one that fog leaves free

// Part of the pixel around a ray from the camera that the disc of the sun covers. The disc is a few pixels wide and
// thousands of times as bright as the sky, so the centre alone would make it too large or too small by much.
static float sun_cover(constant FastParams& f, Vec3 direction) {
    const float radius = f_sqrt(f.sky.sun_chord2), pixel = pixel_spread(f.camera, direction, f.height);
    const float away = length(direction - f.sky.sun_direction);
    if (away >= radius + pixel) return 0.0f;
    if (away <= radius - pixel) return 1.0f;
    const FilmPoint film = camera_project(f.camera, f.camera.position + direction, float(f.width), float(f.height));
    u32 inside = 0u;
    for (u32 i = 0; i < 64u; ++i) {
        const float x = film.x - 0.5f + (float(i & 7u) + 0.5f) / 8.0f, y = film.y - 0.5f + (float(i >> 3) + 0.5f) / 8.0f;
        inside += in_sun(f.sky, camera_direction(f.camera, x, y, float(f.width), float(f.height))) ? 1u : 0u;
    }
    return float(inside) / 64.0f;
}

// What the sun sends to a surface point if nothing is in the way, by one light sample. Scattered rays that find the sun
// take the rest, see light_share_of_sun().
struct SunLight {
    Vec3 direction;
    Vec3 diffuse, specular;  // contribution = base_color * diffuse + specular
    bool valid;
};
static SunLight sun_light(constant FastParams& f, FastPoint x, Sample2 u) {
    SunLight s;
    s.direction = sample_sun(f.sky, u);
    s.diffuse = s.specular = vec3(0.0f);
    const Vec3 wi = to_local(x.basis, s.direction);
    s.valid = x.brdf.wo.z > 0.0f && wi.z > 0.0f && dot(x.normal, s.direction) > 0.0f;
    if (!s.valid) return s;
    const BrdfTerms terms = eval_brdf_terms(x.material, x.brdf, wi);
    const float pdf = sun_pdf(f.sky), scale = wi.z * mis_power(pdf, terms.pdf) / pdf;
    s.diffuse = f.sky.sun_radiance * (terms.diffuse * scale);
    s.specular = terms.specular * f.sky.sun_radiance * scale;
    return s;
}
// Weight of the sun that a scattered ray found by itself.
static float light_share_of_sun(constant FastParams& f, float brdf_pdf) { return mis_power(brdf_pdf, sun_pdf(f.sky)); }

// --- Spots ----------------------------------------------------------------------------------------

// Factor on the emission of a lamp with the normal n, towards d.
static float shape_of(constant FastBindings& r, device const GpuInstance& in, Vec3 n, Vec3 d, float t);

// A light as light_at() gives it, as it shines at `from` out of its point (b1, b2).
static LightTriangle shaped(constant FastBindings& r, LightTriangle l, u32 index, float b1, float b2, Vec3 from, float t) {
    if (!kSpots) return l;
    const Vec3 d = from - (l.v0 + l.edge1 * b1 + l.edge2 * b2);
    l.emission = l.emission * shape_of(r, r.instances[r.light_items[index].instance], normalize(l.area_normal), normalize(d), t);
    return l;
}

// Part of the light that passes a segment, in the glass `medium` or outside of any.
static Vec3 transmitted(constant FastParams& f, constant FastBindings& r, u32 medium, Vec3 origin, Vec3 direction,
                        float distance) {
    if (kGlass && medium != 0u) return absorb(r.materials[medium - 1u].absorption, distance);
    return vec3(kFog ? fog_transmittance(f.fog, origin, direction, distance) : 1.0f);
}
constant bool kAirMatters = kGlass || kFog;  // may transmitted() be anything but one?

// --- Rays -----------------------------------------------------------------------------------------

static RayHit trace_closest(Tlas tlas, Vec3 origin, Vec3 direction, float t, u32 mask = kAllRays) {
    const auto h = make_intersector(false).intersect(make_ray(origin, direction, 1e30f), tlas, mask SORA_AT_TIME(t));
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
                            float t, HoleKey key, u32 mask = kAllRays) {
    if (!kCutouts) return trace_closest(tlas, origin, direction, t, mask);
    metal::raytracing::ray ray = make_ray(origin, direction, 1e30f);
    RayHit hit;
    for (;;) {
        const auto h = make_intersector(false).intersect(ray, tlas, mask SORA_AT_TIME(t));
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

static float shape_of(constant FastBindings& r, device const GpuInstance& in, Vec3 n, Vec3 d, float t) {
    return emission_shape(r.profiles[in.material], n, transform_at(in, t).c0, d);
}

static bool moves(device const GpuInstance& in) {
#if SORA_MOTION
    return !(Affine(in.open) == Affine(in.close));
#else
    return false;
#endif
}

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
    return is_glossy(m) || !is_black(diffuse_color(m)) || (kGlass && m.transmission > 0.0f);
}

static u32 instance_of(SurfacePoint s) { return s.instance & ~(kGlass ? kSeenFromFront | kThroughGlass : kSeenFromFront); }
static bool through_glass(SurfacePoint s) { return kGlass && s.depth > 0.0f && (s.instance & kThroughGlass) != 0u; }

// The surface at the centre of a pixel, unpacked. Without textures all pixels of one instance share its material.
static Material material_of(constant FastBindings& r, SurfacePoint s, device const PixelLook* looks, u32 pixel) {
    Material m = r.materials[r.instances[instance_of(s)].material];
    if (kTextures) {
        m.base_color = from_half(looks[pixel].base_color, 1.0f);
#if SORA_LAYERS
        const metal::float2 widths = metal::unpack_unorm4x8_to_float(u32(as_type<metal::ushort>(looks[pixel].roughness))).xy;
        m.roughness = widths.x;
        m.clearcoat_roughness = widths.y;
#else
        m.roughness = float(looks[pixel].roughness);
#endif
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

static FastPoint stored_point(CameraBasis c, constant FastParams& f, device const SeenPoint* points, metal::uint2 g,
                                 SurfacePoint s, Material m) {
    if (through_glass(s)) {
        const SeenPoint p = points[g.y * f.width + g.x];
        return fast_point(p.position, unpack_normal(s.geometric_normal), unpack_normal(s.shading_normal),
                             unpack_normal(p.to_eye), m);
    }
    const Vec3 view = view_position(c, f, metal::int2(g), s.depth);
    return fast_point(c.position + view, unpack_normal(s.geometric_normal), unpack_normal(s.shading_normal),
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
            l.emission = l.emission * sample_texture(r.textures, texture, surface_uv(in, item.primitive, b1, b2), false).color;
        if (kCutouts) l.emission = l.emission * surface_coverage(r, in, item.primitive, b1, b2);
    }
    return l;
}
// Is a light the same all over and in all directions, and does the camera see it? Only the outlines of such lights are
// drawn, see mark_outline().
static bool is_plain_light(constant FastBindings& r, u32 instance) {
    device const Material& m = r.materials[r.instances[instance].material];
    if (kHidden && r.profiles[r.instances[instance].material].hidden != 0u) return false;
    if (kSpots) {
        device const EmissionProfile& p = r.profiles[r.instances[instance].material];
        if (p.curve_count != 0u || p.gobo_period > 0.0f || p.beam_cos > 1e-6f || p.falloff_cos > 1e-6f) return false;
    }
    return !(kTextures && m.emission_tex != kNoTexture) &&
           !(kCutouts && (m.opacity < 1.0f || m.alpha_cutoff > 0.0f || m.base_color_tex != kNoTexture));
}

struct LightPick {
    u32 light;  // kNoLight when no candidate contributes
    float b1, b2;
    float target;
    float weight;  // W
};

// Resampled importance sampling: draws `count` candidates by power, stratified over the alias table,
// and keeps one with probability proportional to its unshadowed contribution at x.
static LightPick choose_light(constant FastParams& f, constant FastBindings& r, FastPoint x, u32 count,
                              float share, Sample2 pick, Sample2 point, float t) {
    LightPick best;
    best.light = kNoLight;
    best.b1 = best.b2 = best.target = best.weight = 0.0f;
    if (f.light_count == 0) return best;
    Selection s = begin_selection(pick.y);
    const FastTarget at = target_point(x);
    for (u32 i = 0; i < count; ++i) {
        const LightSlot slot = light_slot((float(i) + pick.x) / float(count), f.light_count);
        const AliasEntry entry = r.light_table[slot.index];
        const u32 index = slot.fraction < entry.threshold ? slot.index : entry.alias;
        const Sample2 b = sample_triangle(rotate_r2(point, i));
        const LightTriangle l = shaped(r, light_at(r, index, t, b.x, b.y), index, b.x, b.y, x.origin, t);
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
// and one on the segment, and counts with all the light that it brings unless something is in the way.
static Vec3 fog_light(constant FastParams& f, constant FastBindings& r, Tlas tlas, Vec3 origin, Vec3 direction, float end,
                      float t, u32 count, Sample2 pick, Sample2 point, float along, HoleKey key,
                      thread u32& shadow_rays) {
    const Fog fog = f.fog;
    const float opacity = fog_opacity(fog, origin, direction, end);
    Selection s = begin_selection(pick.y);
    Vec3 value = vec3(0.0f), place = vec3(0.0f), to_light = vec3(0.0f, 1.0f, 0.0f);
    float target = 0.0f;
    for (u32 i = 0; i < count; ++i) {
        const LightSlot slot = light_slot((float(i) + pick.x) / float(count), f.light_count);
        const AliasEntry entry = r.light_table[slot.index];
        const u32 index = slot.fraction < entry.threshold ? slot.index : entry.alias;
        const Sample2 b = sample_triangle(rotate_r2(point, i));
        const LightTriangle l = light_at(r, index, t, b.x, b.y);
        const Vec3 light = l.v0 + l.edge1 * b.x + l.edge2 * b.y;
        const DistanceSample d =
            sample_fog_distance(fog, origin, direction, end, opacity, light, fraction(along + float(i) * 0.61803399f));
        if (!(d.pdf > 0.0f)) continue;
        const Vec3 p = origin + direction * d.distance, way = light - p;
        const float distance2 = dot(way, way), distance = f_sqrt(distance2);
        const float facing = -dot(l.area_normal, way) / distance;  // area times cosine
        if (!(facing > 0.0f)) continue;
        const Vec3 emission = kSpots ? shaped(r, l, index, b.x, b.y, p, t).emission : l.emission;
        const Vec3 v = emission * (fog_scattering(fog, origin, direction, d.distance, p, way / distance, distance) *
                                   facing / distance2);
        const float weight = luminance(v);
        s = select_finite(s, weight / (l.pick_pdf * d.pdf * float(count)));
        if (s.taken) {
            value = v;
            target = weight;
            place = p;
            to_light = way;
        }
    }
    if (!(target > 0.0f)) return vec3(0.0f);
    const float distance = length(to_light);
    const Vec3 wi = to_light / distance;
    value = value * contribution_weight(s.sum, target);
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
        s.hit = trace_closest(f, r, tlas, s.origin, s.direction, t, key, kHidden && s.events == 0u ? kCameraRays : kAllRays);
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
            if (kSun) {
                const float cover = centre && s.events == 0u ? sun_cover(f, s.direction)
                                    : in_sun(f.sky, s.direction) ? 1.0f
                                                                 : 0.0f;
                s.shown = s.shown + s.weight * f.sky.sun_radiance * cover;
            }
            s.weight = vec3(0.0f);
            return s;
        }
        if (kGlass && s.medium != 0u) s.weight = s.weight * transmitted(f, r, s.medium, s.origin, s.direction, end);
        s.distance += end;
        const Vec3 wo = -s.direction;
        s.surface = surface_at(r, s.hit, wo, t);
        // Rays other than the centre of a pixel share it with others, which average what they see.
        const float width = centre ? s.distance * pixel_spread(f.camera, direction, f.height) : 0.0f;
        s.material = material_at(r, s.hit, s.surface, s.direction, width, t, true);
        if (s.surface.cos_front > 0.0f) {
            Vec3 emission = s.material.emission;
            if (kSpots && !is_black(emission))
                emission = emission * shape_of(r, r.instances[s.hit.instance], s.surface.ng, wo, t);
            s.shown = s.shown + s.weight * emission;
        }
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
