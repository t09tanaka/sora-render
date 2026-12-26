// Fast pipeline, second half: temporal accumulation, wavelet filter and the resolve that puts
// albedo, emission and antialiased edges back. Works on linear radiance and never clamps it.

static Material material_of(constant FastBindings& r, SurfaceIdentity id) {
    return r.materials[id.material & ~kSeenFromFront];
}

// Factors that take a filtered signal back to radiance, see diffuse_transmission().
struct Remodulation {
    Vec3 diffuse, specular;
};
static Remodulation remodulation(Material m, float cos_o) {
    return {m.base_color * diffuse_transmission(m, cos_o), specular_albedo(m, cos_o)};
}

// FilteredSignal unpacked. Half precision ends at 65504; what a single wild sample exceeds of that is
// lost, but an infinity would take the whole neighbourhood with it.
struct Signal {
    metal::half3 diffuse_a, diffuse_b, specular_a, specular_b;
    float diffuse_variance, specular_variance;
    float share_a;
};
static metal::packed_half3 to_half(Vec3 v, float scale) {
    return metal::packed_half3(metal::min(metal::float3(v.x, v.y, v.z) * scale, 65504.0f));
}
static Vec3 from_half(metal::half3 v, float scale) {
    return vec3(float(v.x) * scale, float(v.y) * scale, float(v.z) * scale);
}
static Signal load_signal(device const FilteredSignal& s) {
    Signal r;
    r.diffuse_a = s.diffuse_a;
    r.diffuse_b = s.diffuse_b;
    r.specular_a = s.specular_a;
    r.specular_b = s.specular_b;
    r.diffuse_variance = float(s.diffuse_deviation) * float(s.diffuse_deviation);
    r.specular_variance = float(s.specular_deviation) * float(s.specular_deviation);
    r.share_a = float(s.share_a);
    return r;
}
static void store_signal(device FilteredSignal& out, Signal s) {
    out.diffuse_a = s.diffuse_a;
    out.diffuse_b = s.diffuse_b;
    out.specular_a = s.specular_a;
    out.specular_b = s.specular_b;
    out.diffuse_deviation = half(metal::min(f_sqrt(s.diffuse_variance), 65504.0f));
    out.specular_deviation = half(metal::min(f_sqrt(s.specular_variance), 65504.0f));
    out.share_a = half(s.share_a);
    out.pad0 = 0.0h;
}

// Mean of the two chains, back in units of radiance.
struct SurfaceLight {
    Vec3 diffuse, specular;
};
static SurfaceLight surface_light(device const FilteredSignal& packed, float signal_scale) {
    const Signal s = load_signal(packed);
    const float unit = 1.0f / signal_scale;
    SurfaceLight l;
    l.diffuse = lerp(from_half(s.diffuse_b, unit), from_half(s.diffuse_a, unit), s.share_a);
    l.specular = lerp(from_half(s.specular_b, unit), from_half(s.specular_a, unit), s.share_a);
    return l;
}

static ChainPair zero_pair() {
    ChainPair c;
    c.a = c.b = vec3(0.0f);
    c.count_a = c.count_b = 0.0f;
    return c;
}

// Adds the sums of this frame to a mean that stands for at most `cap` samples per chain.
static ChainPair blend(ChainPair history, ChainPair sums, float cap) {
    ChainPair r;
    const float na = f_min(history.count_a, cap), nb = f_min(history.count_b, cap);
    r.count_a = na + sums.count_a;
    r.count_b = nb + sums.count_b;
    r.a = r.count_a > 0.0f ? (history.a * na + sums.a) / r.count_a : vec3(0.0f);
    r.b = r.count_b > 0.0f ? (history.b * nb + sums.b) / r.count_b : vec3(0.0f);
    return r;
}

// Squared distance of one chain's mean from the true colour, estimated from one difference between the
// chains: unbiased but very noisy.
static float chain_variance(ChainPair c) {
    if (c.count_a <= 0.0f || c.count_b <= 0.0f) return 0.0f;
    const Vec3 d = c.a - c.b;
    return 0.5f * dot(d, d);
}
static Vec3 chain_or(Vec3 mine, float count, Vec3 other) { return count > 0.0f ? mine : other; }

static ChainPair fetch_history(constant FastParams& f, constant FastBindings& r, float x, float y, u32 taps,
                               bool specular) {
    const int x0 = int(f_floor(x - 0.5f)), y0 = int(f_floor(y - 0.5f));
    const float fx = x - 0.5f - float(x0), fy = y - 0.5f - float(y0);
    ChainPair sum = zero_pair();
    float total = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if ((taps & (1u << u32(k))) == 0u) continue;
        const float w = ((k & 1) != 0 ? fx : 1.0f - fx) * ((k >> 1) != 0 ? fy : 1.0f - fy);
        const u32 q = u32(y0 + (k >> 1)) * f.width + u32(x0 + (k & 1));
        ChainPair h;
        if (specular) h = r.previous_history[q].specular;
        else h = r.previous_history[q].diffuse;
        sum.a = sum.a + h.a * w;
        sum.b = sum.b + h.b * w;
        sum.count_a += h.count_a * w;
        sum.count_b += h.count_b * w;
        total += w;
    }
    if (total <= 1e-3f) return zero_pair();
    sum.a = sum.a / total;
    sum.b = sum.b / total;
    sum.count_a /= total;
    sum.count_b /= total;
    return sum;
}

// Mean curvature of the surface around a pixel, from the normals of its direct neighbours.
static float curvature_at(constant FastParams& f, constant FastBindings& r, metal::uint2 g, SurfacePosition p,
                          SurfaceIdentity id) {
    const Vec3 n = unpack_normal(id.shading_normal);
    float sum = 0.0f, count = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const metal::int2 q = metal::int2(g) + metal::int2(k == 0 ? 1 : k == 1 ? -1 : 0, k == 2 ? 1 : k == 3 ? -1 : 0);
        if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
        const u32 index = u32(q.y) * f.width + u32(q.x);
        const SurfaceIdentity other = r.identities[index];
        if (other.instance != id.instance) continue;
        const Vec3 dn = unpack_normal(other.shading_normal) - n, dx = r.positions[index].position - p.position;
        const float d2 = dot(dx, dx);
        if (dot(dn, dn) > 0.1f || d2 <= 0.0f) continue;  // a crease is not curvature
        sum += dot(dn, dx) / d2;
        count += 1.0f;
    }
    return count > 0.0f ? sum / count : 0.0f;
}

// Pixels around a film position of the previous frame that show the surface `old`.
static u32 matching_taps(constant FastParams& f, constant FastBindings& r, float x, float y, SurfacePosition old,
                         SurfaceIdentity id, u32 instance) {
    const int x0 = int(f_floor(x - 0.5f)), y0 = int(f_floor(y - 0.5f));
    u32 taps = 0u;
    for (int k = 0; k < 4; ++k) {
        const int qx = x0 + (k & 1), qy = y0 + (k >> 1);
        if (qx < 0 || qy < 0 || qx >= int(f.width) || qy >= int(f.height)) continue;
        const u32 q = u32(qy) * f.width + u32(qx);
        if (same_surface(old, id, r.previous_positions[q], r.previous_identities[q], instance)) taps |= 1u << u32(k);
    }
    return taps;
}

// --- Has the light changed? ---------------------------------------------------------------------------

static TileChange add(TileChange a, TileChange b) {
    a.count += b.count;
    a.sum += b.sum;
    a.new_noise += b.new_noise;
    a.old_noise += b.old_noise;
    a.samples += b.samples;
    return a;
}

// One threadgroup compares the new samples of its tile with the history of the same surface points.
kernel void fast_change(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        threadgroup TileChange* partial [[threadgroup(0)]],
                        u32 lane [[thread_index_in_threadgroup]],
                        u32 simd_group [[simdgroup_index_in_threadgroup]],
                        u32 simd_groups [[simdgroups_per_threadgroup]],
                        metal::uint2 tile [[threadgroup_position_in_grid]],
                        metal::uint2 g [[thread_position_in_grid]]) {
    float count = 0.0f, difference = 0.0f, new_noise = 0.0f, old_noise = 0.0f, samples = 0.0f;
    const u32 pixel = g.y * f.width + g.x;
    const Track track = r.tracks[pixel];
    if (track.taps != 0u) {
        const ChainPair now = r.sums[pixel].diffuse,
                        old = fetch_history(f, r, r.motion[pixel].x, r.motion[pixel].y, track.taps, false);
        if (now.count_a > 0.0f && now.count_b > 0.0f && old.count_a > 0.0f && old.count_b > 0.0f) {
            const SurfacePosition p = r.positions[pixel];
            const SurfaceIdentity id = r.identities[pixel];
            const float cos_o = dot(unpack_normal(id.shading_normal), normalize(f.camera.position - p.position));
            const float scale = 1.0f / diffuse_transmission(material_of(r, id), cos_o);
            const float a = luminance(now.a) * scale / now.count_a, b = luminance(now.b) * scale / now.count_b;
            const float old_a = luminance(old.a), old_b = luminance(old.b);
            const float level = 0.5f * (old_a + old_b);
            if (level > 0.0f) {
                const float weight = 1.0f / level;
                const float n = 0.5f * (now.count_a + now.count_b), old_n = 0.5f * (old.count_a + old.count_b);
                const float chains = 0.25f * weight * weight * (old_a - old_b) * (old_a - old_b);
                count = 1.0f;
                difference = (0.5f * (a + b) - level) * weight;
                new_noise = 0.25f * weight * weight * (a - b) * (a - b) + chains;
                old_noise = chains * old_n / n + chains;
                samples = n;
            }
        }
    }
    threadgroup TileChange& part = partial[simd_group];
    count = metal::simd_sum(count);
    difference = metal::simd_sum(difference);
    new_noise = metal::simd_sum(new_noise);
    old_noise = metal::simd_sum(old_noise);
    samples = metal::simd_sum(samples);
    if (metal::simd_is_first()) {
        part.count = count;
        part.sum = difference;
        part.new_noise = new_noise;
        part.old_noise = old_noise;
        part.samples = samples;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (lane != 0u) return;
    TileChange total = partial[0];
    for (u32 i = 1; i < simd_groups; ++i) total = add(total, partial[i]);
    r.tiles[tile.y * ((f.width + kChangeTile - 1u) / kChangeTile) + tile.x] = total;
}

// A small tile sees a shadow edge pass, a larger area a faint change of all light.
kernel void fast_history_limit(constant FastParams& f [[buffer(kFastBufParams)]],
                               constant FastBindings& r [[buffer(kFastBufBindings)]],
                               metal::uint2 g [[thread_position_in_grid]]) {
    const int width = int((f.width + kChangeTile - 1u) / kChangeTile),
              height = int((f.height + kChangeTile - 1u) / kChangeTile);
    float limit = 1e9f;
    TileChange sum;
    sum.count = sum.sum = sum.new_noise = sum.old_noise = sum.samples = sum.pad0 = sum.pad1 = sum.pad2 = 0.0f;
    for (int radius = 0; radius <= 2; ++radius) {
        for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx) {
                if (metal::max(metal::abs(dx), metal::abs(dy)) != radius) continue;  // the ring not yet counted
                const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= width || q.y >= height) continue;
                sum = add(sum, r.tiles[q.y * width + q.x]);
            }
        if (sum.count > 0.0f)
            limit = f_min(limit,
                          history_limit(sum.sum / sum.count, f_max(sum.new_noise, sum.old_noise) / sum.count, sum.count,
                                        4.5f - 0.75f * float(radius), kFilteredPixels, sum.samples / sum.count));
    }
    r.history_limits[g.y * u32(width) + g.x] = limit;
}

kernel void fast_temporal(constant FastParams& f [[buffer(kFastBufParams)]],
                          constant FastBindings& r [[buffer(kFastBufBindings)]],
                          metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const SurfacePosition p = r.positions[pixel];
    const SurfaceIdentity id = r.identities[pixel];
    Accumulated now = r.sums[pixel];
    FilterGuide guide;
    guide.depth = 0.0f;
    guide.normal = id.shading_normal;
    guide.surface = id.instance ^ (id.material & kSeenFromFront);
    float lobe_pixels = kMaxLobe;
    Accumulated out;
    out.diffuse = out.specular = zero_pair();
    out.nearness = out.nearness_weight = out.pad0 = out.pad1 = 0.0f;

    if (p.depth > 0.0f) {
        guide.depth = p.depth;
        const Material material = material_of(r, id);
        const float cos_o = dot(unpack_normal(id.shading_normal), normalize(f.camera.position - p.position));
        const Vec3 scale = specular_albedo(material, cos_o);
        const Vec3 inverse = vec3(1.0f / scale.x, 1.0f / scale.y, 1.0f / scale.z);
        const float transmission = 1.0f / diffuse_transmission(material, cos_o);
        now.diffuse.a = now.diffuse.a * transmission;
        now.diffuse.b = now.diffuse.b * transmission;
        now.specular.a = now.specular.a * inverse;
        now.specular.b = now.specular.b * inverse;
        // What the surface reflects, over a small window: single samples are too noisy.
        float near = 0.0f, near_weight = 0.0f;
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
                const u32 index = u32(q.y) * f.width + u32(q.x);
                if (r.identities[index].instance != id.instance) continue;
                near += r.sums[index].nearness;
                near_weight += r.sums[index].nearness_weight;
            }
        const Track track = r.tracks[pixel];
        const SurfaceMotion m = r.motion[pixel];
        ChainPair diffuse = zero_pair(), specular = zero_pair();
        const bool accumulate = (f.flags & kFastDenoise) != 0u;
        if (accumulate && track.taps != 0u) {
            diffuse = fetch_history(f, r, m.x, m.y, track.taps, false);
            const Accumulated before = r.previous_history[track.nearest];
            near += before.nearness;
            near_weight += before.nearness_weight;
        }
        if (near_weight > 0.0f) {
            const Vec3 to_eye = normalize(f.camera.position - p.position);
            const float object = distance_from_nearness(p.depth, near / near_weight);
            const float image = mirror_image_distance(object, curvature_at(f, r, g, p, id), cos_o);
            // A lobe of half-width 2 alpha blurs what it reflects by its share of the image distance.
            const float angle = 2.0f * ggx_alpha(material.roughness) * image / (p.depth + image);
            lobe_pixels = angle * float(f.height) / length(f.camera.up);
            if (accumulate && m.previous_depth > 0.0f) {
                // A reflection sticks to its mirror image, not to the surface it is seen in.
                const FilmPoint film =
                    camera_project(f.previous_camera, p.position - to_eye * image, float(f.width), float(f.height));
                const u32 taps =
                    matching_taps(f, r, film.x, film.y, p, id, r.previous_transforms[id.instance].instance);
                if (taps != 0u) specular = fetch_history(f, r, film.x, film.y, taps, true);
            }
        }
        out.nearness = near * 0.5f;  // a short memory
        out.nearness_weight = near_weight * 0.5f;
        const u32 tile = (g.y / kChangeTile) * ((f.width + kChangeTile - 1u) / kChangeTile) + g.x / kChangeTile;
        const float limit = accumulate ? r.history_limits[tile] : 0.0f;
        out.diffuse = blend(diffuse, now.diffuse, f_min(kDiffuseMemory, limit));
        out.specular = blend(specular, now.specular, f_min(kSpecularMemory, limit));
    }
    guide.lobe = pack_unorm16x2(unpack_unorm16(r.surface_materials[pixel].roughness_metallic), lobe_pixels / kMaxLobe);
    r.history[pixel] = out;
    r.guides[pixel] = guide;
    const float scale = f.signal_scale, count = out.diffuse.count_a + out.diffuse.count_b;
    Signal s;
    s.diffuse_a = to_half(chain_or(out.diffuse.a, out.diffuse.count_a, out.diffuse.b), scale);
    s.diffuse_b = to_half(chain_or(out.diffuse.b, out.diffuse.count_b, out.diffuse.a), scale);
    s.specular_a = to_half(chain_or(out.specular.a, out.specular.count_a, out.specular.b), scale);
    s.specular_b = to_half(chain_or(out.specular.b, out.specular.count_b, out.specular.a), scale);
    s.diffuse_variance = chain_variance(out.diffuse) * scale * scale;
    s.specular_variance = chain_variance(out.specular) * scale * scale;
    s.share_a = count > 0.0f ? out.diffuse.count_a / count : 0.5f;
    store_signal(r.signals[0][pixel], s);
}

// --- Spatial filter -------------------------------------------------------------------------------

static Vec3 guide_position(constant FastParams& f, metal::int2 g, float depth) {
    const float u = 2.0f * (float(g.x) + 0.5f) / float(f.width) - 1.0f;
    const float v = 1.0f - 2.0f * (float(g.y) + 0.5f) / float(f.height);
    return (f.camera.forward + f.camera.right * u + f.camera.up * v) * depth;  // relative to the eye
}

// Same surface, similar orientation, close to the tangent plane.
static float geometry_weight(FilterGuide p, Vec3 n, Vec3 at, FilterGuide q, Vec3 other) {
    if (q.depth <= 0.0f || q.surface != p.surface) return 0.0f;
    const float cosine = f_max(dot(n, unpack_normal(q.normal)), 0.0f);
    return f_exp(kNormalPower * (cosine - 1.0f) - f_abs(dot(n, other - at)) / (kPlaneTolerance * p.depth));
}

// The two chains give one difference per pixel; averaging its square over the neighbourhood makes a
// usable variance out of it.
kernel void fast_variance(constant FastParams& f [[buffer(kFastBufParams)]],
                          constant FastBindings& r [[buffer(kFastBufBindings)]],
                          metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    Signal c = load_signal(r.signals[0][pixel]);
    const FilterGuide p = r.guides[pixel];
    if (p.depth > 0.0f) {
        const Vec3 n = unpack_normal(p.normal);
        const Vec3 at = guide_position(f, metal::int2(g), p.depth);
        float total = 0.0f, diffuse = 0.0f, specular = 0.0f;
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
                const u32 index = u32(q.y) * f.width + u32(q.x);
                const FilterGuide other = r.guides[index];
                const float w = geometry_weight(p, n, at, other, guide_position(f, q, other.depth));
                if (w <= 0.0f) continue;
                const float d = float(r.signals[0][index].diffuse_deviation),
                            s = float(r.signals[0][index].specular_deviation);
                diffuse += w * d * d;
                specular += w * s * s;
                total += w;
            }
        if (total > 0.0f) {
            c.diffuse_variance = diffuse / total;
            c.specular_variance = specular / total;
        }
    }
    store_signal(r.signals[1][pixel], c);
}

static float color_weight(metal::half3 difference, float variance, float sigma) {
    const metal::float3 d = metal::float3(difference);
    return color_weight(vec3(d.x, d.y, d.z), variance, sigma);
}

kernel void fast_wavelet(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         constant FastPass& pass [[buffer(kFastBufPass)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    device const FilteredSignal* source = r.signals[pass.source];
    const Signal c = load_signal(source[pixel]);
    const FilterGuide p = r.guides[pixel];
    if (p.depth <= 0.0f) {
        store_signal(r.signals[pass.source ^ 1u][pixel], c);
        return;
    }
    const Vec3 n = unpack_normal(p.normal);
    const Vec3 at = guide_position(f, metal::int2(g), p.depth);
    const float centre = 0.25f;
    metal::float3 diffuse_a = metal::float3(c.diffuse_a) * centre, diffuse_b = metal::float3(c.diffuse_b) * centre;
    metal::float3 specular_a = metal::float3(c.specular_a) * centre, specular_b = metal::float3(c.specular_b) * centre;
    float diffuse_variance = c.diffuse_variance * centre * centre,
          specular_variance = c.specular_variance * centre * centre;
    float diffuse_total = centre, specular_total = centre;
    // A glossy lobe turns with the normal: the sharper it is, the closer the normals have to agree.
    const float roughness = unpack_unorm16(p.lobe);
    const float specular_power =
        f_max(0.5f / f_max(roughness * roughness * roughness * roughness, 1e-4f), kNormalPower);
    const float lobe = f_max(unpack_unorm16(p.lobe >> 16) * kMaxLobe, 0.5f);
    const float falloff = float(pass.step * pass.step) / (2.0f * lobe * lobe);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const metal::int2 q = metal::int2(g) + metal::int2(dx, dy) * int(pass.step);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const FilterGuide other = r.guides[index];
            if (other.depth <= 0.0f || other.surface != p.surface) continue;
            const Signal s = load_signal(source[index]);
            const float kernel_weight = (dx == 0 || dy == 0) ? 0.125f : 0.0625f;
            const float cosine = f_max(dot(n, unpack_normal(other.normal)), 0.0f);
            const float plane = f_abs(dot(n, guide_position(f, q, other.depth) - at)) / (kPlaneTolerance * p.depth);
            const float gd = kernel_weight * f_exp(kNormalPower * (cosine - 1.0f) - plane);
            const float gs = kernel_weight * f_exp(specular_power * (cosine - 1.0f) - plane -
                                                   falloff * float(dx * dx + dy * dy));
            const float vd = 0.5f * (c.diffuse_variance + s.diffuse_variance),
                        vs = 0.5f * (c.specular_variance + s.specular_variance);
            // A real edge shows in both chains, an outlier only in one. Taking the larger of the two
            // weights stops at the first and averages the second away, whichever chain holds it.
            const float wd = gd * f_max(color_weight(s.diffuse_a - c.diffuse_a, vd, kDiffuseEdge),
                                        color_weight(s.diffuse_b - c.diffuse_b, vd, kDiffuseEdge));
            const float ws = gs * f_max(color_weight(s.specular_a - c.specular_a, vs, kSpecularEdge),
                                        color_weight(s.specular_b - c.specular_b, vs, kSpecularEdge));
            diffuse_a += metal::float3(s.diffuse_a) * wd;
            diffuse_b += metal::float3(s.diffuse_b) * wd;
            specular_a += metal::float3(s.specular_a) * ws;
            specular_b += metal::float3(s.specular_b) * ws;
            diffuse_total += wd;
            specular_total += ws;
            diffuse_variance += s.diffuse_variance * wd * wd;
            specular_variance += s.specular_variance * ws * ws;
        }
    Signal out;
    out.diffuse_a = metal::half3(diffuse_a / diffuse_total);
    out.diffuse_b = metal::half3(diffuse_b / diffuse_total);
    out.specular_a = metal::half3(specular_a / specular_total);
    out.specular_b = metal::half3(specular_b / specular_total);
    out.diffuse_variance = diffuse_variance / (diffuse_total * diffuse_total);
    out.specular_variance = specular_variance / (specular_total * specular_total);
    out.share_a = c.share_a;
    store_signal(r.signals[pass.source ^ 1u][pixel], out);
}

// --- Resolve --------------------------------------------------------------------------------------

static Vec3 emitted(Material m, bool front) { return front ? m.emission : vec3(0.0f); }

static bool neighbours_differ(constant FastParams& f, constant FastBindings& r, metal::uint2 g, SurfacePosition p,
                              SurfaceIdentity id) {
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const SurfaceIdentity other = r.identities[index];
            if (other.instance != id.instance) return true;
            if (id.instance == kNoHit) continue;
            if (((other.material ^ id.material) & kSeenFromFront) != 0u) return true;
            if (dot(unpack_normal(other.shading_normal), unpack_normal(id.shading_normal)) < 0.9f) return true;
            if (!on_same_plane(p.position, unpack_normal(id.geometric_normal), r.positions[index].position, p.depth,
                               0.02f))
                return true;
        }
    return false;
}

// Marks every pixel that the outline of a visible light passes through. Lights are bright enough for
// a sliver thinner than a pixel to matter, and no pixel centre may ever hit one. One thread per
// triangle edge walks along the edge's major axis.
kernel void fast_mark_lights(constant FastParams& f [[buffer(kFastBufParams)]],
                             constant FastBindings& r [[buffer(kFastBufBindings)]],
                             u32 i [[thread_position_in_grid]]) {
    const LightTriangle l = light_at(r, i / 3u, 0.5f);
    const Vec3 normal = cross(l.edge1, l.edge2);
    if (dot(normal, f.camera.position - l.v0) <= 0.0f) return;  // dark side
    const u32 k = i % 3u;
    Vec3 a = k == 0u ? l.v0 : k == 1u ? l.v0 + l.edge1 : l.v0 + l.edge2;
    Vec3 b = k == 0u ? l.v0 + l.edge1 : k == 1u ? l.v0 + l.edge2 : l.v0;
    // Clip against a plane just in front of the eye.
    const float near = 1e-3f;
    const float da = dot(a - f.camera.position, f.camera.forward), db = dot(b - f.camera.position, f.camera.forward);
    if (da < near && db < near) return;
    if (da < near) a = a + (b - a) * ((near - da) / (db - da));
    if (db < near) b = b + (a - b) * ((near - db) / (da - db));
    const FilmPoint pa = camera_project(f.camera, a, float(f.width), float(f.height));
    const FilmPoint pb = camera_project(f.camera, b, float(f.width), float(f.height));
    const bool steep = f_abs(pb.y - pa.y) > f_abs(pb.x - pa.x);
    float u0 = steep ? pa.y : pa.x, v0 = steep ? pa.x : pa.y;
    float u1 = steep ? pb.y : pb.x, v1 = steep ? pb.x : pb.y;
    if (u0 > u1) {
        const float u = u0, v = v0;
        u0 = u1;
        v0 = v1;
        u1 = u;
        v1 = v;
    }
    const float slope = u1 > u0 ? (v1 - v0) / (u1 - u0) : 0.0f;
    const float limit = float(steep ? f.height : f.width);
    const float across = float(steep ? f.width : f.height);
    for (float u = f_floor(f_max(u0, 0.0f)); u < f_min(u1, limit) || u == f_floor(f_max(u0, 0.0f)); u += 1.0f) {
        if (u >= limit) break;
        const float lo = v0 + (f_max(u, u0) - u0) * slope, hi = v0 + (f_min(u + 1.0f, u1) - u0) * slope;
        for (float v = f_floor(f_min(lo, hi)); v <= f_max(lo, hi); v += 1.0f) {
            if (v < 0.0f || v >= across) continue;
            const u32 x = u32(steep ? v : u), y = u32(steep ? u : v);
            r.marks[y * f.width + x] = 1u;
        }
    }
}

// Writes pixels that show one surface and queues the others.
kernel void fast_resolve(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         constant FastPass& pass [[buffer(kFastBufPass)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         threadgroup atomic_uint& group_total [[threadgroup(0)]],
                         threadgroup u32& group_base [[threadgroup(1)]],
                         u32 lane [[thread_index_in_threadgroup]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const SurfacePosition p = r.positions[pixel];
    const SurfaceIdentity id = r.identities[pixel];
    Vec3 color = f.environment;
    Demand demand;
    demand.diffuse = demand.specular = 0.0f;
    if (id.instance != kNoHit) {
        const Material m = material_of(r, id);
        const Signal s = load_signal(r.signals[pass.source][pixel]);
        const SurfaceLight light = surface_light(r.signals[pass.source][pixel], f.signal_scale);
        const Remodulation scale =
            remodulation(m, dot(unpack_normal(id.shading_normal), normalize(f.camera.position - p.position)));
        color = emitted(m, (id.material & kSeenFromFront) != 0u) + scale.diffuse * light.diffuse +
                scale.specular * light.specular;
        const ChainPair d = r.history[pixel].diffuse, c = r.history[pixel].specular;
        const float brightness = (luminance(color) + 0.01f) * f.signal_scale;
        const float diffuse = luminance(scale.diffuse) / brightness, specular = luminance(scale.specular) / brightness;
        demand.diffuse = s.diffuse_variance * diffuse * diffuse * (d.count_a + d.count_b) / 6.0f;
        demand.specular = s.specular_variance * specular * specular * (c.count_a + c.count_b) / 6.0f;
    }
    r.linear[pixel] = color;
    r.demand[pixel] = demand;
    const bool edge = r.marks[pixel] != 0u || neighbours_differ(f, r, g, p, id);
    const u32 at = append({&group_total, &group_base, lane}, &counters[kEdgeCount], edge ? 1u : 0u);
    if (edge) r.edges[at] = pixel;
}

kernel void fast_prepare_edges(device FastCounters& c [[buffer(kFastBufCounters)]]) {
    c.edge_groups[0] = (c.edge_count + kGroupSize - 1u) / kGroupSize;
    c.edge_groups[1] = c.edge_groups[2] = 1u;
}

// Filtered light for a surface point inside pixel g, taken from the nearby pixel centres that show
// the same surface.
static bool gather(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, metal::int2 g, float x,
                   float y, u32 instance, u32 side, Surface s, float depth, int radius, thread SurfaceLight& out) {
    float total = 0.0f;
    out.diffuse = out.specular = vec3(0.0f);
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
            const metal::int2 q = g + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const SurfaceIdentity id = r.identities[index];
            if (id.instance != instance || (id.material & kSeenFromFront) != side) continue;
            const float cosine = dot(unpack_normal(id.shading_normal), s.ns);
            if (cosine < 0.8f || !on_same_plane(s.position, s.ng, r.positions[index].position, depth, 0.02f)) continue;
            const float ex = float(q.x) + 0.5f - x, ey = float(q.y) + 0.5f - y;
            const float w = f_exp(-(ex * ex + ey * ey) * 1.5f + 32.0f * (cosine - 1.0f));
            const SurfaceLight c = surface_light(r.signals[pass.source][index], f.signal_scale);
            out.diffuse = out.diffuse + c.diffuse * w;
            out.specular = out.specular + c.specular * w;
            total += w;
        }
    if (total <= 0.0f) return false;
    out.diffuse = out.diffuse / total;
    out.specular = out.specular / total;
    return true;
}

// Filtered light of one surface that shows in the pixel at hand.
struct LitSurface {
    u32 instance, side;
    Vec3 normal;
    SurfaceLight light;
};

// Pixels on an edge: visibility is sampled densely with primary rays alone, which are cheap, and
// each hit is lit by the already filtered light of its own surface.
kernel void fast_edges(constant FastParams& f [[buffer(kFastBufParams)]],
                       constant FastBindings& r [[buffer(kFastBufBindings)]],
                       constant FastPass& pass [[buffer(kFastBufPass)]],
                       Tlas tlas [[buffer(kFastBufTlas)]],
                       device atomic_uint* counters [[buffer(kFastBufCounters)]],
                       u32 i [[thread_position_in_grid]]) {
    u32 rays = 0;
    if (i < atomic_load_explicit(&counters[kEdgeCount], memory_order_relaxed)) {
        const u32 pixel = r.edges[i];
        const metal::uint2 g(pixel % f.width, pixel / f.width);
        const Sample2 start = screen_sample(f, g, f.frame, kDimCoverage);
        const Sample2 clock = screen_sample(f, g, f.frame, kDimShutter);
#if SORA_MOTION
        const u32 plain = kMovingEdgeRays;  // motion blur makes coverage noisier than an edge does
#else
        const u32 plain = kEdgeRays;
#endif
        const u32 count = r.marks[pixel] != 0u ? kOutlineRays : plain;
        Vec3 sum = vec3(0.0f);
        LitSurface known[3];  // most rays meet the same two or three surfaces
        u32 looked_up = 0;
        for (u32 k = 0; k < count; ++k) {
            const Sample2 film = rotate_r2(start, k);
            const float x = float(g.x) + film.x, y = float(g.y) + film.y;
            const float t = rotate_r2(clock, k).y;
            const Vec3 direction = camera_direction(f.camera, x, y, float(f.width), float(f.height));
            const RayHit hit = trace_closest(tlas, f.camera.position, direction, t);
            ++rays;
            if (hit.instance == kNoHit) {
                sum = sum + f.environment;
                continue;
            }
            const Surface s = surface_at(r, hit, -direction, t);
            const Material m = r.materials[s.material];
            const bool front = s.cos_front > 0.0f;
            sum = sum + emitted(m, front);
            if (!scatters(m)) continue;
            const u32 side = front ? kSeenFromFront : 0u;
            SurfaceLight light;
            bool found = false;
            for (u32 i = 0; i < metal::min(looked_up, 3u) && !found; ++i) {
                found =
                    known[i].instance == hit.instance && known[i].side == side && dot(known[i].normal, s.ns) > 0.98f;
                if (found) light = known[i].light;
            }
            if (!found) {
                const float depth = dot(s.position - f.camera.position, f.camera.forward);
                if (!gather(f, r, pass, metal::int2(g), x, y, hit.instance, side, s, depth, 1, light) &&
                    !gather(f, r, pass, metal::int2(g), x, y, hit.instance, side, s, depth, 3, light))
                    continue;
                known[looked_up++ % 3u] = {hit.instance, side, s.ns, light};
            }
            const Remodulation scale = remodulation(m, dot(s.ns, -direction));
            sum = sum + scale.diffuse * light.diffuse + scale.specular * light.specular;
        }
        r.linear[pixel] = sum / float(count);
    }
    rays = metal::simd_sum(rays);
    if (metal::simd_is_first() && rays > 0u)
        atomic_fetch_add_explicit(&counters[kPathRays], rays, memory_order_relaxed);
}
