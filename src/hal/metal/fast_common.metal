// Helpers shared by the kernels of the fast pipeline: tracing, surfaces, random numbers and light
// selection. Compiled once for each value of SORA_MOTION; without motion every ray sees time 0.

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

static bool scatters(Material m) { return m.metallic > 0.0f || m.specular > 0.0f || !is_black(m.base_color); }

// The surface at the centre of a pixel, unpacked. All pixels of one instance share its material.
static Material material_of(constant FastBindings& r, SurfacePoint s) {
    return r.materials[r.instances[s.instance & ~kSeenFromFront].material];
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

static ShadingPoint stored_point(CameraBasis c, constant FastParams& f, metal::uint2 g, SurfacePoint s, Material m) {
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
        const LightTriangle l = light_at(r, index, t);
        const Sample2 b = sample_triangle(rotate_r2(point, i));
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
