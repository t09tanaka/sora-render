// Helpers shared by the kernels of the fast pipeline: tracing, surfaces, random numbers and light
// selection. Compiled once for each value of SORA_MOTION; without motion every ray sees time 0.

// --- Random numbers -------------------------------------------------------------------------------

// Decisions at the first hit are stratified over the screen, see sample_2d_screen().
SORA_CONSTANT u32 kDimShutter = 0u;
SORA_CONSTANT u32 kDimLightPick = 1u;
SORA_CONSTANT u32 kDimLightPoint = 2u;
SORA_CONSTANT u32 kDimScatter = 3u;
SORA_CONSTANT u32 kDimLobe = 4u;
SORA_CONSTANT u32 kDimReuse = 5u;
SORA_CONSTANT u32 kDimCoverage = 6u;

static Sample2 screen_sample(constant FastParams& f, metal::uint2 g, u32 sample, u32 dimension) {
    return sample_2d_screen(f.seed, morton_code(g.x, g.y), sample, dimension);
}

// Later decisions scatter over the scene, where neighbouring pixels no longer have much in common.
static Sample2 path_sample(u32 key, u32 dimension) {
    const UInt3 h = pcg3d(key, dimension, 0x2c1b3c6du);
    Sample2 r;
    r.x = unit_float(h.x);
    r.y = unit_float(h.y);
    return r;
}

// --- Rays -----------------------------------------------------------------------------------------

struct RayHit {
    float distance;
    u32 instance;  // kNoHit on a miss
    u32 primitive;
    float b1, b2;
};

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

// Time of one path. On a surface that stands still every sample has its own, so that the noise of
// moving shadows differs between the chains; on a moving one it is the time of the primary hit.
static float path_time(constant FastParams& f, constant FastBindings& r, metal::uint2 g, u32 pixel, u32 sample) {
#if SORA_MOTION
    const float t = r.motion[pixel].shutter_t;
    return t == kAnyTime ? screen_sample(f, g, sample, kDimShutter).x : t;
#else
    return 0.0f;
#endif
}

static ShadingPoint stored_point(constant FastBindings& r, SurfacePosition p, SurfaceIdentity id, Vec3 eye) {
    return shading_point(p.position, unpack_normal(id.geometric_normal), unpack_normal(id.shading_normal),
                         normalize(eye - p.position), r.materials[id.material & ~kSeenFromFront]);
}

static bool scatters(Material m) { return m.metallic > 0.0f || m.specular > 0.0f || !is_black(m.base_color); }

// --- Lights ---------------------------------------------------------------------------------------

static LightTriangle light_at(constant FastBindings& r, u32 index, float t) {
    LightTriangle l = r.lights[index];
#if SORA_MOTION
    const LightMotion m = r.light_motion[index];
    l.v0 = l.v0 + m.v0 * t;
    l.edge1 = l.edge1 + m.edge1 * t;
    l.edge2 = l.edge2 + m.edge2 * t;
    l.area = 0.5f * length(cross(l.edge1, l.edge2));
#endif
    return l;
}

struct LightChoice {
    u32 light;  // kNoLight when no candidate contributes
    float b1, b2;
    float weight;  // W
    Vec3 emission;
    LightContribution value;
};

// Resampled importance sampling: draws `count` candidates by power, stratified over the alias table,
// and keeps one with probability proportional to its unshadowed contribution at x.
static LightChoice choose_light(constant FastParams& f, constant FastBindings& r, ShadingPoint x, u32 count,
                                Sample2 pick, Sample2 point, float t) {
    LightChoice best;
    best.light = kNoLight;
    best.b1 = best.b2 = best.weight = 0.0f;
    best.emission = vec3(0.0f);
    best.value.target = 0.0f;
    if (f.light_count == 0) return best;
    Selection s = begin_selection(pick.y);
    for (u32 i = 0; i < count; ++i) {
        const LightSlot slot = light_slot((float(i) + pick.x) / float(count), f.light_count);
        u32 index = slot.index;
        LightTriangle l = light_at(r, index, t);
        if (slot.fraction >= l.alias_threshold) {
            index = l.alias;
            l = light_at(r, index, t);
        }
        const Sample2 b = sample_triangle(rotate_r2(point, i));
        const LightContribution c = light_contribution(x, l, b.x, b.y, kLightShare);
        s = select(s, c.target / (l.pick_pdf * float(count)));
        if (s.taken) {
            best.light = index;
            best.b1 = b.x;
            best.b2 = b.y;
            best.emission = l.emission;
            best.value = c;
        }
    }
    best.weight = contribution_weight(s.sum, best.value.target);
    return best;
}
