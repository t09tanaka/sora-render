// Fast pipeline, second half: temporal accumulation, wavelet filter and the resolve that puts
// albedo, emission and antialiased edges back. Works on linear radiance and never clamps it. All
// colours are in the units of the half precision records until the resolve.

// Factors that take a filtered signal back to radiance, see diffuse_transmission().
struct Remodulation {
    Vec3 diffuse, specular;
};
static Remodulation remodulation(Material m, float cos_o) {
    return {diffuse_color(m) * diffuse_part(m, cos_o), specular_part(m, cos_o)};
}

// --- History --------------------------------------------------------------------------------------

struct ChainPairs {
    ChainPair diffuse, specular;
};
static ChainPair zero_pair() {
    ChainPair c;
    c.a = c.b = vec3(0.0f);
    c.count_a = c.count_b = 0.0f;
    return c;
}

// The samples of this frame without the part of the BRDF that turns with the view; sums, not means.
static ChainPairs fresh_light(FreshSamples s, Material m, float cos_o) {
    const Vec3 albedo = specular_part(m, cos_o), inverse = vec3(1.0f / albedo.x, 1.0f / albedo.y, 1.0f / albedo.z);
    const float transmission = 1.0f / diffuse_part(m, cos_o);
    ChainPairs c;
    c.diffuse.a = s.diffuse[0] * transmission;
    c.diffuse.b = s.diffuse[1] * transmission;
    c.specular.a = s.specular[0] * inverse;
    c.specular.b = s.specular[1] * inverse;
    c.diffuse.count_a = c.specular.count_a = s.counts[0];
    c.diffuse.count_b = c.specular.count_b = s.counts[1];
    return c;
}

// Weights of a cubic spline through four points for a place between the second and the third (Catmull & Rom 1974).
static metal::float4 spline(float t) {
    const float t2 = t * t, t3 = t2 * t;
    return 0.5f * metal::float4(-t3 + 2.0f * t2 - t, 3.0f * t3 - 5.0f * t2 + 2.0f, -3.0f * t3 + 4.0f * t2 + t, t3 - t2);
}

// The history of one signal at a place of the previous frame: means of the colours, in the units of this frame, and
// of the numbers of samples. `taps` tells which of the four pixels around show the right surface.
//
// The place lies between pixels in every frame anew, and plain interpolation would blur the history a little each
// time, by several pixels in the end. So where all pixels around show one surface, and `sharp` tells that the light has
// details to lose, a spline takes its place. Those in the corners of its 4 x 4 pixels count next to nothing and are
// left out.
static ChainPair fetch_history(constant FastParams& f, constant FastBindings& r, float x, float y, u32 taps,
                               bool specular, bool sharp) {
    device const History* history = specular ? r.previous_specular_history : r.previous_diffuse_history;
    const Footprint p = footprint(x, y);
    const float unit = f.signal_scale / f.previous_signal_scale;
    ChainPair out = zero_pair();
    float total = 0.0f, total_a = 0.0f, total_b = 0.0f;
    bool smooth = sharp && taps == kAllTaps && p.x0 > 0 && p.y0 > 0 && p.x0 + 2 < int(f.width) && p.y0 + 2 < int(f.height);
    metal::float2 counts[4];
    for (u32 k = 0; k < 4u; ++k) {
        counts[k] = 0.0f;
        if ((taps & (1u << k)) == 0u) continue;
        const float w = tap_weight(p, k);
        const u32 q = u32(tap(p, k).y) * f.width + u32(tap(p, k).x);
        const HistoryCounts n = r.previous_counts[q];
        counts[k] = specular ? metal::float2(n.specular_a, n.specular_b) : metal::float2(n.diffuse_a, n.diffuse_b);
        out.count_a += counts[k].x * w;
        out.count_b += counts[k].y * w;
        total += w;
        smooth = smooth && shows_one_surface(r.previous_needed[q]);
    }
    if (total <= 0.0f) return out;
    out.count_a /= total;
    out.count_b /= total;
    if (smooth) {
        const metal::float4 wx = spline(p.fx), wy = spline(p.fy);
        metal::float3 sum_a(0.0f), sum_b(0.0f);
        float weights = 0.0f;
        half least = 0.0h;
        for (u32 j = 0; j < 4u; ++j)
            for (u32 i = 0; i < 4u; ++i) {
                if ((i == 0u || i == 3u) && (j == 0u || j == 3u)) continue;
                const History h = history[(u32(p.y0) + j - 1u) * f.width + u32(p.x0) + i - 1u];
                const float w = wx[i] * wy[j];
                sum_a += metal::float3(metal::half3(h.a)) * w;
                sum_b += metal::float3(metal::half3(h.b)) * w;
                weights += w;
                least = metal::min(least, metal::min(h.a.x, h.b.x));  // is any of them kNoColor?
            }
        if (least >= 0.0h) {
            const metal::float3 a = metal::max(sum_a / weights, 0.0f) * unit, b = metal::max(sum_b / weights, 0.0f) * unit;
            out.a = vec3(a.x, a.y, a.z);
            out.b = vec3(b.x, b.y, b.z);
            return out;
        }
    }
    metal::float3 a(0.0f), b(0.0f);
    for (u32 k = 0; k < 4u; ++k) {
        if ((taps & (1u << k)) == 0u) continue;
        const float w = tap_weight(p, k);
        const History h = history[u32(tap(p, k).y) * f.width + u32(tap(p, k).x)];
        if (counts[k].x > 0.0f) {
            a += metal::float3(metal::half3(h.a)) * w;
            total_a += w;
        }
        if (counts[k].y > 0.0f) {
            b += metal::float3(metal::half3(h.b)) * w;
            total_b += w;
        }
    }
    a *= unit / f_max(total_a, 1e-6f);
    b *= unit / f_max(total_b, 1e-6f);
    out.a = vec3(a.x, a.y, a.z);
    out.b = vec3(b.x, b.y, b.z);
    return out;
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

// Share of chain A in the mean of the two, by the number of samples.
static float share_of_a(ChainPair c) {
    const float count = c.count_a + c.count_b;
    return count > 0.0f ? c.count_a / count : 0.5f;
}
// Root of the variance of that mean, estimated from one difference between the chains: unbiased where
// both count the same, on the safe side elsewhere, but very noisy.
static float deviation_of_mean(ChainPair c) {
    if (c.count_a <= 0.0f || c.count_b <= 0.0f) return -1.0f;
    const float share = share_of_a(c);
    return f_max(share, 1.0f - share) * length(c.a - c.b);
}

// --- Has the light changed? ---------------------------------------------------------------------------

// Sums over the pixels of a tile. New light minus old light tells what has changed, but it is as noisy as single
// samples are. So the light sample that each pixel used in the previous frame is also taken a second time, which
// comes out exactly the same unless the scene has changed in between (Schied et al. 2018, "Gradient Estimation
// for Real-Time Adaptive Temporal Filtering"). That misses what is not direct light, and lights that were off.
static SignalChange compare(ChainPair fresh, ChainPair old, float step) {
    const float n = fresh.count_a + fresh.count_b, share = share_of_a(old);
    const float a = luminance(old.a), b = luminance(old.b), level = f_lerp(b, a, share);
    const float spread = f_max(share, 1.0f - share) * (a - b);
    const float difference = luminance(fresh.a + fresh.b) / n - level;
    return {level, difference, difference * difference, spread * spread * ((old.count_a + old.count_b) / n + 1.0f),
            step, step * step};
}
static SignalChange add(SignalChange a, SignalChange b) {
    return {a.level + b.level, a.difference + b.difference, a.squares + b.squares, a.old_noise + b.old_noise,
            a.step + b.step, a.step_squares + b.step_squares};
}
static TileChange add(TileChange a, TileChange b) {
    return {add(a.diffuse, b.diffuse), add(a.specular, b.specular), a.count + b.count, a.samples + b.samples};
}

// Luminance of the light sample of the previous frame's pixel `q`, in the scene as it is now, minus what it was.
// A surface that has not moved is lit at the very same point; one that has, where it is seen now, at `g`.
static metal::float2 step_of_sample(constant FastParams& f, constant FastBindings& r, Tlas tlas, metal::uint2 g, u32 q,
                                    SurfacePoint s) {
    const metal::uint2 before(q % f.width, q / f.width);
    const Reservoir sample = unpack_reservoir(r.previous_reservoirs[q]);
    const bool lamp = f.light_count > 0u && sample.light != kNoLight;
    if (!kSun && !lamp) return metal::float2(0.0f);
    const u32 instance = instance_of(s);
    device const GpuInstance& in = r.instances[instance];
    const PreviousTransform was = r.previous_transforms[instance];
    const bool still = Affine(in.open) == was.open && Affine(in.close) == was.close;
    const Material m = still ? material_of(r, s, r.previous_looks, q) : material_of(r, s, g.y * f.width + g.x);
    const FastPoint x = still ? stored_point(f.previous_camera, f, r.previous_points, before, r.previous_surfaces[q], m)
                                 : stored_point(f.camera, f, r.points, g, s, m);
#if SORA_MOTION
    float t = r.tracks[g.y * f.width + g.x].shutter_t;
    if (t == kAnyTime) {
        const ChainSample number = regular_sample(f.previous_first_sample, parity_of(before));
        t = sample_2d_chain(f.seed, before.x, before.y, number, f.previous_layers, kDimShutter).x;
    } else if (still) {
        t = sample_2d_screen(f.seed, morton_code(before.x, before.y), f.frame - 1u, kDimSurfaceTime * 4u).x;
    }
#else
    const float t = 0.0f;
#endif
    const SeenPoint seen = kGlass ? (still ? r.previous_points[q] : r.points[g.y * f.width + g.x]) : SeenPoint{};
    const u32 medium = through_glass(still ? r.previous_surfaces[q] : s) ? seen.medium : 0u;
    const u32 number = pack_sample(regular_sample(f.previous_first_sample, parity_of(before)));
    metal::float2 now(0.0f);
    if (lamp) {
        LightTriangle l = shaped(r, light_at(r, sample.light, t, sample.b1, sample.b2), sample.light, sample.b1,
                                 sample.b2, x.origin, t);
        const LightContribution c = light_contribution(x, l, sample.b1, sample.b2, kLightShare);
        if (kAirMatters) l.emission = l.emission * transmitted(f, r, medium, x.origin, c.direction, c.distance);
        if (c.target > 0.0f &&
            visible(f, r, tlas, x.origin, c.direction, c.distance, t, hole_key(q, number, light_segment(0u))))
            now = metal::float2(c.diffuse * luminance(l.emission), luminance(c.specular * l.emission)) *
                  (sample.weight * f.signal_scale);
    }
    // The first slot of that pixel held the light of the sun as well.
    if (kSun) {
        // As screen_sample() did there, with the number of samples of that frame.
        const Sample2 on_sun = sample_2d_chain(f.seed, before.x, before.y, unpack_sample(number), f.previous_layers, kDimSun);
        const SunLight sun = sun_light(f, x, on_sun);
        if (sun.valid && visible(f, r, tlas, x.origin, sun.direction, kSunDistance, t,
                                 hole_key(q, number, kSunSegment))) {
            const Vec3 passed =
                kAirMatters ? transmitted(f, r, medium, x.origin, sun.direction, 1e30f) : vec3(1.0f);
            now = now + metal::float2(luminance(sun.diffuse * passed), luminance(sun.specular * passed)) * f.signal_scale;
        }
    }
    const metal::float2 then = metal::float2(r.previous_direct[q]) * (f.signal_scale / f.previous_signal_scale);
    // Rounded to half precision, equal values may differ by a little.
    return metal::select(now - then, metal::float2(0.0f), metal::abs(now - then) <= 2e-3f * then);
}

// One threadgroup compares its tile with the history of the same surface points.
kernel void fast_change(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        threadgroup TileChange* parts [[threadgroup(0)]],
                        u32 lane [[thread_index_in_threadgroup]],
                        metal::uint2 tile [[threadgroup_position_in_grid]],
                        metal::uint2 size [[threads_per_threadgroup]],
                        metal::uint2 g [[thread_position_in_grid]]) {
    const SignalChange nothing = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    TileChange part = {nothing, nothing, 0.0f, 0.0f};
    const u32 pixel = g.y * f.width + g.x;
    const Track track = r.tracks[pixel];
    const u32 taps = u32(track.taps) & kAllTaps;
    if (taps != 0u) {
        const SurfacePoint s = r.surfaces[pixel];
        const Material m = material_of(r, s, pixel);
        const float cos_o = dot(unpack_normal(s.shading_normal), direction_to_eye(f, r, metal::int2(g), s));
        const ChainPairs now = fresh_light(fresh_samples(f, r, pass, pixel), m, cos_o),
                         old = {fetch_history(f, r, track.x, track.y, taps, false, true),
                                fetch_history(f, r, track.x, track.y, taps, true, filter_roughness(m, cos_o) < kBlurredLobe)};
        const float n = now.diffuse.count_a + now.diffuse.count_b;
        if (n > 0.0f && old.diffuse.count_a > 0.0f && old.diffuse.count_b > 0.0f) {
            metal::float2 step(0.0f);
            if ((f.flags & kFastSameLights) != 0u && (kSun || f.light_count > 0u) && scatters(m)) {
                step = step_of_sample(f, r, tlas, g, nearest_tap(f, track.x, track.y, taps), s);
                step /= metal::float2(diffuse_part(m, cos_o), luminance(specular_part(m, cos_o)));
            }
            part = {compare(now.diffuse, old.diffuse, step.x), compare(now.specular, old.specular, step.y), 1.0f,
                    0.5f * n};
        }
    }
    parts[lane] = part;
    // Sums in pairs, pairs of pairs and so on.
    const u32 threads = size.x * size.y;
    for (u32 stride = 1; stride < threads; stride *= 2u) {
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (lane % (2u * stride) == 0u && lane + stride < threads) parts[lane] = add(parts[lane], parts[lane + stride]);
    }
    if (lane == 0u) r.tiles[tile.y * ((f.width + kChangeTile - 1u) / kChangeTile) + tile.x] = parts[0];
}

static float limit_of(SignalChange c, float count, float samples, float deviations) {
    if (c.level <= 0.0f) return c.difference > 0.0f ? 0.0f : 1e9f;  // nothing at all before
    // The noise of the new samples is what their differences scatter by over the region. A bright path
    // that few pixels found raises it, and so does not pass for a change of the light.
    const float mean = c.difference / count, level = c.level / count;
    const float variance = f_max((c.squares - c.difference * mean) / f_max(count - 1.0f, 1.0f), c.old_noise / count);
    const float limit = history_limit(mean / level, variance / (level * level), count, deviations, kFilteredPixels,
                                      samples / count);
    // Steps need no such caution. Their mean is only uncertain because few samples feel a shadow pass.
    const float step = c.step / count, scatter = (c.step_squares - c.step * step) / f_max(count - 1.0f, 1.0f) / count;
    const float step2 = step * step - kStepDeviations * kStepDeviations * f_max(scatter, 0.0f);
    if (step2 <= 0.0f) return limit;
    return f_min(limit, memory_of_change(kLagWeight * f_sqrt(step2) / level, c.old_noise / count / (level * level),
                                         kFilteredPixels, samples / count));
}

// A small tile sees a shadow edge pass, a larger area a faint change of all light.
kernel void fast_history_limit(constant FastParams& f [[buffer(kFastBufParams)]],
                               constant FastBindings& r [[buffer(kFastBufBindings)]],
                               metal::uint2 g [[thread_position_in_grid]]) {
    const int width = int((f.width + kChangeTile - 1u) / kChangeTile),
              height = int((f.height + kChangeTile - 1u) / kChangeTile);
    HistoryLimit limit = {1e9f, 1e9f};
    const SignalChange nothing = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    TileChange sum = {nothing, nothing, 0.0f, 0.0f};
    for (int radius = 0; radius <= 2; ++radius) {
        for (int dy = -radius; dy <= radius; ++dy)
            for (int dx = -radius; dx <= radius; ++dx) {
                if (metal::max(metal::abs(dx), metal::abs(dy)) != radius) continue;  // the ring not yet counted
                const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= width || q.y >= height) continue;
                sum = add(sum, r.tiles[q.y * width + q.x]);
            }
        if (sum.count < 8.0f) continue;  // too few to tell noise from a change
        const float deviations = kChangeDeviations - kChangeDeviationsPerRing * float(radius);
        limit.diffuse = f_min(limit.diffuse, limit_of(sum.diffuse, sum.count, sum.samples, deviations));
        limit.specular = f_min(limit.specular, limit_of(sum.specular, sum.count, sum.samples, deviations));
    }
    r.history_limits[g.y * u32(width) + g.x] = limit;
}

// A pixel and those around it pass on what they know of the distance of a reflection. In sum they forget half of it.
SORA_CONSTANT float kNearnessShare = 0.5f / 9.0f;

// --- Temporal accumulation ----------------------------------------------------------------------------

// Mean curvature of the surface around a pixel, from the normals of its direct neighbours.
static float curvature_at(constant FastParams& f, constant FastBindings& r, metal::uint2 g, SurfacePoint s, Vec3 at) {
    const Vec3 n = unpack_normal(s.shading_normal);
    float sum = 0.0f, count = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const metal::int2 q = metal::int2(g) + metal::int2(k == 0 ? 1 : k == 1 ? -1 : 0, k == 2 ? 1 : k == 3 ? -1 : 0);
        if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
        const SurfacePoint other = r.surfaces[u32(q.y) * f.width + u32(q.x)];
        if (other.instance != s.instance) continue;
        if (other.shading_normal == s.shading_normal) {  // flat, as most surfaces are
            count += 1.0f;
            continue;
        }
        const Vec3 dn = unpack_normal(other.shading_normal) - n, dx = view_position(f.camera, f, q, other.depth) - at;
        const float d2 = dot(dx, dx);
        if (dot(dn, dn) > 0.1f || d2 <= 0.0f) continue;  // a crease is not curvature
        sum += dot(dn, dx) / d2;
        count += 1.0f;
    }
    return count > 0.0f ? sum / count : 0.0f;
}

static History pack_history(ChainPair c) {
    History h;
    h.a = c.count_a > 0.0f ? to_half(c.a, 1.0f) : metal::half3(half(kNoColor));
    h.b = c.count_b > 0.0f ? to_half(c.b, 1.0f) : metal::half3(half(kNoColor));
    return h;
}

// Colours, and half the difference between the chains.
static metal::float4 diffuse_of(FilteredSignal s) { return metal::float4(s.diffuse); }
static metal::float4 specular_of(FilteredSignal s) { return metal::float4(s.specular); }
// What exceeds half precision stays at its end. One infinite pixel would turn into NaN as soon as it is subtracted from
// another, and that spreads with every pass. NaN itself is kept, so that it is found and counted.
static metal::half4 signal_to_half(metal::float4 v) {
    return metal::half4(metal::select(v, metal::copysign(metal::float4(65504.0f), v), metal::abs(v) > 65504.0f));
}
static FilteredSignal filtered_signal(metal::float4 diffuse, metal::float4 specular) {
    FilteredSignal s;
    s.diffuse = signal_to_half(diffuse);
    s.specular = signal_to_half(specular);
    return s;
}

static metal::float4 signal(ChainPair c) {
    const bool both = c.count_a > 0.0f && c.count_b > 0.0f;
    const Vec3 mean = lerp(c.b, c.a, share_of_a(c));
    return metal::float4(mean.x, mean.y, mean.z, both ? 0.5f * (luminance(c.a) - luminance(c.b)) : 0.0f);
}

kernel void fast_temporal(constant FastParams& f [[buffer(kFastBufParams)]],
                          constant FastBindings& r [[buffer(kFastBufBindings)]],
                          constant FastPass& pass [[buffer(kFastBufPass)]],
                          device atomic_uint* counters [[buffer(kFastBufCounters)]],
                          metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const SurfacePoint s = r.surfaces[pixel];
    FilterGuide guide;
    guide.depth = s.depth;
    guide.surface = 0u;
    float roughness = 1.0f, lobe_pixels = kMaxLobe;
    ChainPairs out = {zero_pair(), zero_pair()};
    Nearness kept_nearness = {0.0h, 0.0h};

    if (s.depth > 0.0f) {
        const u32 instance = instance_of(s);
        guide.surface = pack_surface(s.shading_normal, instance, s.instance >> 31);
        const Material material = material_of(r, s, pixel);
        const Vec3 at = view_position(f.camera, f, metal::int2(g), s.depth),
                   to_eye = kGlass ? direction_to_eye(f, r, metal::int2(g), s) : normalize(-at);
        const float cos_o = dot(unpack_normal(s.shading_normal), to_eye);
        roughness = filter_roughness(material, cos_o);
        const FreshSamples fresh = fresh_samples(f, r, pass, pixel);
        if (pass.round == 0u) r.direct[pixel] = fresh.direct;
        count_invalid(counters, fresh);
        const ChainPairs now = fresh_light(fresh, material, cos_o);
        // A material that reflects nothing has no such signal, and no history of it either.
        const bool glossy = is_glossy(material);
        float near = float(fresh.nearness.sum), near_weight = float(fresh.nearness.weight);
        const Track track = r.tracks[pixel];
        const u32 taps = u32(track.taps) & kAllTaps;
        ChainPairs old = {zero_pair(), zero_pair()};
        const bool accumulate = (f.flags & kFastDenoise) != 0u;
        float same_reflection = 1.0f;
        if (accumulate && taps != 0u) {
            old.diffuse = fetch_history(f, r, track.x, track.y, taps, false, true);
            if (glossy) {
                // What the surface reflects, over a small window: single samples are too noisy.
                const u32 centre = nearest_tap(f, track.x, track.y, taps);
                const metal::int2 c = metal::int2(int(centre % f.width), int(centre / f.width));
                const u32 known = r.previous_surfaces[centre].instance;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const metal::int2 q = c + metal::int2(dx, dy);
                        if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
                        const u32 index = u32(q.y) * f.width + u32(q.x);
                        if (r.previous_surfaces[index].instance != known) continue;
                        const Nearness before = r.previous_nearness[index];
                        near += float(before.sum) * kNearnessShare;  // geometry, which knows no unit of light
                        near_weight += float(before.weight) * kNearnessShare;
                    }
            }
        }
        if (near_weight > 0.0f) {
            const float view = length(at), cosine = f_max(cos_o, 0.05f), nearest = near / near_weight;
            const MirrorBend bend =
                mirror_bend(view, distance_from_nearness(s.depth, nearest), curvature_at(f, r, g, s, at), cosine);
            // Pixels by which a lobe of half-width 2 alpha blurs what it reflects.
            lobe_pixels = 2.0f * ggx_alpha(roughness) * cosine * cosine / (view * bend.along) * float(f.height) /
                          length(f.camera.up);
            if (accumulate && through_glass(s)) {
                // What is seen in a mirror behind glass is taken to stand still in it.
                if (taps != 0u) old.specular = fetch_history(f, r, track.x, track.y, taps, true, roughness < kBlurredLobe);
            } else if (accumulate && (u32(track.taps) & kHasPrevious) != 0u) {
                // A reflection sticks to its mirror image, not to the surface it is seen in.
                const Vec3 here = f.camera.position + at;
                const Vec3 there = here + reflection_shift(unpack_normal(s.shading_normal), to_eye, view, bend,
                                                           f.previous_camera.position - f.camera.position);
                const FilmPoint film = camera_project(f.previous_camera, there, float(f.width), float(f.height));
                const u32 before = r.previous_transforms[instance].instance | (s.instance & kSeenFromFront);
                const u32 reflected = matching_taps(f, r, film.x, film.y, here, s.depth, s, before);
                if (reflected != 0u) {
                    old.specular = fetch_history(f, r, film.x, film.y, reflected, true, roughness < kBlurredLobe);
                    // The motion of a reflection is only known for what is reflected now. Where that is not
                    // what was reflected there before, the two are at different distances.
                    const Nearness was = r.previous_nearness[nearest_tap(f, film.x, film.y, reflected)];
                    if (float(was.weight) > 0.0f)
                        same_reflection = same_distance(nearest, float(was.sum) / float(was.weight));
                }
            }
        }
        kept_nearness.sum = to_half(near);
        kept_nearness.weight = to_half(near_weight);
        HistoryLimit limit = {1e9f, 1e9f};
        if ((f.flags & (kFastHistory | kFastSettled)) == kFastHistory && accumulate)
            limit = r.history_limits[(g.y / kChangeTile) * ((f.width + kChangeTile - 1u) / kChangeTile) +
                                     g.x / kChangeTile];
        out.diffuse = blend(old.diffuse, now.diffuse, f_min(kDiffuseMemory, limit.diffuse));
        if (glossy)
            out.specular = blend(old.specular, now.specular,
                                 f_min(specular_memory(roughness) * same_reflection, limit.specular));
    }
    r.diffuse_history[pixel] = pack_history(out.diffuse);
    r.specular_history[pixel] = pack_history(out.specular);
    HistoryCounts counts;
    counts.diffuse_a = half(out.diffuse.count_a);
    counts.diffuse_b = half(out.diffuse.count_b);
    counts.specular_a = half(out.specular.count_a);
    counts.specular_b = half(out.specular.count_b);
    r.counts[pixel] = counts;
    r.nearness[pixel] = kept_nearness;
    r.guides[pixel] = guide;
    r.lobes[pixel] = pack_unorm16x2(roughness, lobe_pixels / kMaxLobe);

    r.signals[0][pixel] = filtered_signal(signal(out.diffuse), signal(out.specular));
    r.deviations[0][pixel] =
        metal::half2(to_half(deviation_of_mean(out.diffuse)), to_half(deviation_of_mean(out.specular)));
}

// --- Spatial filter -------------------------------------------------------------------------------

static float brightness(metal::float4 v) { return luminance(vec3(v.x, v.y, v.z)); }

// The normal of a FilterGuide in half precision. A product of two of them would say nothing about small angles;
// half their squared distance is one minus the cosine as well, and exact enough for the sharpest lobe.
static metal::half3 filter_normal(u32 surface) {
    const metal::half2 uv = metal::half2(half(int(surface & 0x7ffu) - 1023), half(int((surface >> 11) & 0x7ffu) - 1023)) *
                            half(1.0f / 1023.0f);
    metal::half3 n(uv, 1.0h - metal::abs(uv.x) - metal::abs(uv.y));
    const half fold = metal::max(-n.z, 0.0h);
    n.xy -= metal::select(metal::half2(-fold), metal::half2(fold), n.xy >= 0.0h);
    return metal::normalize(n);
}
static float tilt(metal::half3 a, metal::half3 b) {
    const metal::float3 d = metal::float3(a - b);
    return 0.5f * metal::dot(d, d);
}

// The two chains give one difference per pixel; averaging its square over the neighbourhood makes a
// usable variance out of it. That misses what is rare: now and then both chains of a pixel find the same
// kind of bright path at once and agree on a wrong colour. So a pixel that is brighter than all but two
// of its neighbours gets the distance to them for a deviation, and the filter spreads its light around.
//
// A pixel that stands for less than half as many samples as those around it, because they have a history and
// it does not, takes the samples it lacks from them.
kernel void fast_variance(constant FastParams& f [[buffer(kFastBufParams)]],
                          constant FastBindings& r [[buffer(kFastBufBindings)]],
                          metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const FilterGuide p = r.guides[pixel];
    metal::float2 variance(0.0f), samples(1.0f);
    FilteredSignal out = r.signals[0][pixel];
    if (p.depth > 0.0f) {
        const metal::half3 n = filter_normal(p.surface);
        const ViewAlong along = view_along(f.camera, f, metal::int2(g), surface_normal(p.surface));
        const float place = p.depth * along.centre, per_distance = 1.0f / (kPlaneTolerance * p.depth);
        const metal::float4 c_diffuse = diffuse_of(out), c_specular = specular_of(out);
        const float diffuse = brightness(c_diffuse), specular = brightness(c_specular);
        Smallest3 diffuse_gaps = no_values(), specular_gaps = no_values();
        float total = 0.0f;
        metal::float2 pairs(0.0f), pooled(0.0f), own(0.0f);
        metal::float4 pooled_diffuse(0.0f), pooled_specular(0.0f);
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = metal::abs(dy) - 2; dx <= 2 - metal::abs(dy); ++dx) {
                const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
                const u32 index = u32(q.y) * f.width + u32(q.x);
                const FilterGuide other = r.guides[index];
                if (other.depth <= 0.0f || !same_instance(other.surface, p.surface)) continue;
                const float plane = f_abs(distance_along(along, float(dx), float(dy), other.depth) - place);
                const float w = f_exp(-kNormalPower * tilt(n, filter_normal(other.surface)) - plane * per_distance);
                const metal::float2 noise = metal::float2(r.deviations[0][index]);
                const HistoryCounts n = r.counts[index];
                const metal::float2 count(float(n.diffuse_a) + float(n.diffuse_b),
                                          float(n.specular_a) + float(n.specular_b));
                // The variance of one sample, from the pixels that have both chains.
                const metal::float2 both = metal::select(metal::float2(w), metal::float2(0.0f), noise < 0.0f);
                variance += both * count * noise * noise;
                pairs += both;
                total += w;
                const FilteredSignal s = r.signals[0][index];
                const metal::float4 s_diffuse = diffuse_of(s), s_specular = specular_of(s);
                pooled += w * count;
                pooled_diffuse += w * count.x * s_diffuse;
                pooled_specular += w * count.y * s_specular;
                if (dx == 0 && dy == 0) own = count;
                if (metal::abs(dx) > 1 || metal::abs(dy) > 1 || (dx == 0 && dy == 0) || w < 0.1f) continue;
                const metal::float3 dd = c_diffuse.xyz - s_diffuse.xyz, ds = c_specular.xyz - s_specular.xyz;
                diffuse_gaps = add_value(diffuse_gaps, diffuse > brightness(s_diffuse) ? metal::dot(dd, dd) : 0.0f);
                specular_gaps = add_value(specular_gaps, specular > brightness(s_specular) ? metal::dot(ds, ds) : 0.0f);
            }
        const metal::float2 lack = metal::max(0.5f * pooled / total - own, 0.0f);
        samples = metal::max(own + lack, 0.5f);
        const metal::float2 borrowed = lack / samples;
        variance = metal::select(metal::float2(0.0f), variance / pairs, pairs > 0.0f) / samples;
        if (diffuse_gaps.third < 1e30f) {
            const metal::float2 gap = metal::float2(diffuse_gaps.third, specular_gaps.third);
            variance = metal::max(variance, gap * (1.0f - borrowed) * (1.0f - borrowed));
        }
        out = filtered_signal(
            pooled.x > 0.0f ? metal::mix(c_diffuse, pooled_diffuse / pooled.x, borrowed.x) : c_diffuse,
            pooled.y > 0.0f ? metal::mix(c_specular, pooled_specular / pooled.y, borrowed.y) : c_specular);
    }
    r.signals[1][pixel] = out;
    r.deviations[1][pixel] = metal::half2(to_half(f_sqrt(variance.x)), to_half(f_sqrt(variance.y)));
    r.samples[pixel] = metal::half2(samples);
}

// The eight pixels around one, those at its corners first.
SORA_CONSTANT metal::int2 kRing[8] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}, {0, -1}, {-1, 0}, {1, 0}, {0, 1}};

template <u32 kTaps>
static void wavelet(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, metal::uint2 g) {
    const u32 pixel = g.y * f.width + g.x;
    device const FilteredSignal* source = r.signals[pass.source];
    device const Half2* noise = r.deviations[pass.source];
    const FilteredSignal c = source[pixel];
    const FilterGuide p = r.guides[pixel];
    if (p.depth <= 0.0f) {
        r.signals[pass.source ^ 1u][pixel] = c;
        r.deviations[pass.source ^ 1u][pixel] = metal::half2(0.0h);
        return;
    }
    const metal::half3 n = filter_normal(p.surface);
    ViewAlong along = view_along(f.camera, f, metal::int2(g), surface_normal(p.surface));
    along.right *= float(pass.step);
    along.down *= float(pass.step);
    const float place = p.depth * along.centre;
    const metal::float2 own = metal::float2(noise[pixel]), vc = own * own;
    const float centre = 0.25f;
    // Sums and differences of these need more range and more digits than half precision has.
    const metal::float4 c_diffuse = diffuse_of(c), c_specular = specular_of(c);
    metal::float4 diffuse = c_diffuse * centre, specular = c_specular * centre;
    metal::float2 total(centre), squares(centre * centre), sum_wv = vc * centre, sum_w2v = vc * (centre * centre);
    // A glossy lobe turns with the normal: the sharper it is, the closer the normals have to agree.
    const u32 packed_lobe = r.lobes[pixel];
    const float roughness = unpack_unorm16(packed_lobe);
    const metal::float2 power(
        kNormalPower, f_max(0.5f / f_max(roughness * roughness * roughness * roughness, 1e-4f), kNormalPower));
    const float lobe = f_max(unpack_unorm16(packed_lobe >> 16) * kMaxLobe, 0.5f);
    const float falloff = float(pass.step * pass.step) / (2.0f * lobe * lobe);
    const float per_distance = 1.0f / (kPlaneTolerance * p.depth);
    // All neighbours are read before any of them is looked at, so that the GPU waits for memory once and not
    // once for each. Whatever does not count gets the weight zero instead of a branch.
    FilterGuide guides[kTaps];
    FilteredSignal signals[kTaps];
    metal::half2 noises[kTaps], samples[kTaps];
    bool inside[kTaps];
    float alike[kTaps];  // reflections in surfaces of different roughness have little in common
    const metal::int2 last = metal::int2(int(f.width), int(f.height)) - 1;
#pragma unroll
    for (u32 k = 0; k < kTaps; ++k) {
        const metal::int2 q = metal::int2(g) + kRing[k] * int(pass.step), held = metal::clamp(q, metal::int2(0), last);
        const u32 index = u32(held.y) * f.width + u32(held.x);
        inside[k] = metal::all(q == held);
        guides[k] = r.guides[index];
        signals[k] = source[index];
        noises[k] = noise[index];
        samples[k] = r.samples[index];
        if (kTextures) alike[k] = f_exp(-kRoughnessEdge * f_abs(unpack_unorm16(r.lobes[index]) - roughness));
    }
    const metal::float2 own_count = 1.0f / metal::float2(r.samples[pixel]);
#pragma unroll
    for (u32 k = 0; k < kTaps; ++k) {
        const FilterGuide other = guides[k];
        const metal::float4 s_diffuse = diffuse_of(signals[k]), s_specular = specular_of(signals[k]);
        const metal::float2 there = metal::float2(noises[k]), v = there * there, offset = metal::float2(kRing[k]);
        const float kernel_weight = kTaps == 4u ? 0.1875f : k < 4u ? 0.0625f : 0.125f;
        const bool counts = inside[k] && other.depth > 0.0f && same_instance(other.surface, p.surface);
        const float plane = f_abs(distance_along(along, offset.x, offset.y, other.depth) - place) * per_distance;
        const metal::float2 geometry = -power * tilt(n, filter_normal(other.surface)) - plane -
                                       metal::float2(0.0f, falloff * metal::dot(offset, offset));
        // A real edge shows in both chains, an outlier only in one. Going by the chain that brings the
        // two pixels closer together stops at the first and averages the second away. One chain has
        // twice the variance of the mean; the noise of the pixels counts half each.
        const metal::float4 dd = s_diffuse - c_diffuse, ds = s_specular - c_specular;
        const metal::float2 distance2(chain_distance2(vec3(dd.x, dd.y, dd.z), dd.w),
                                      chain_distance2(vec3(ds.x, ds.y, ds.z), ds.w));
        const metal::float2 tolerance2 = kColorEdge * kColorEdge * (vc + v) + 1e-12f;
        // Pixels with fewer samples count less. Not the other way round: more samples also mean an older
        // history, which must not take over where the light has just changed.
        metal::float2 w = metal::select(metal::float2(0.0f),
                                              kernel_weight * metal::min(metal::float2(samples[k]) * own_count, 1.0f) *
                                                  metal::exp(geometry - metal::sqrt(distance2 / tolerance2)),
                                              counts);
        if (kTextures) w.y *= alike[k];
        diffuse += s_diffuse * w.x;
        specular += s_specular * w.y;
        total += w;
        squares += w * w;
        sum_wv += w * v;
        sum_w2v += w * w * v;
    }
    r.signals[pass.source ^ 1u][pixel] =
        filtered_signal(diffuse / total.x, specular / total.y);
    const metal::float2 variance(
        variance_of_mean(total.x, squares.x, sum_wv.x, sum_w2v.x, pass.correlation),
        variance_of_mean(total.y, squares.y, sum_wv.y, sum_w2v.y, pass.correlation));
    r.deviations[pass.source ^ 1u][pixel] =
        metal::half2(to_half(f_sqrt(variance.x)), to_half(f_sqrt(variance.y)));
}

kernel void fast_wavelet(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         constant FastPass& pass [[buffer(kFastBufPass)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    wavelet<8u>(f, r, pass, g);
}
kernel void fast_wavelet_wide(constant FastParams& f [[buffer(kFastBufParams)]],
                              constant FastBindings& r [[buffer(kFastBufBindings)]],
                              constant FastPass& pass [[buffer(kFastBufPass)]],
                              metal::uint2 g [[thread_position_in_grid]]) {
    wavelet<4u>(f, r, pass, g);
}

// --- Filter of the veil ---------------------------------------------------------------------------

// Fog and reflections in glass know nothing of the surface behind them, but the light from fog ends where that begins. So
// pixels share it if they show things at about the same depth behind the same glass.
static float veil_alike(constant FastBindings& r, u32 p, u32 q) {
    if (kGlass && r.looks[p].glass != r.looks[q].glass) return 0.0f;
    const float a = r.surfaces[p].depth, b = r.surfaces[q].depth;
    if (a <= 0.0f || b <= 0.0f) return a <= 0.0f && b <= 0.0f ? 1.0f : 0.0f;
    return f_exp(-kVeilDepthPower * f_abs(a - b) / f_max(a, b));
}

// Adds the veil of this frame to its history, and tells how noisy that still is.
kernel void fast_veil_temporal(constant FastParams& f [[buffer(kFastBufParams)]],
                               constant FastBindings& r [[buffer(kFastBufBindings)]],
                               metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const SurfacePoint s = r.surfaces[pixel];
    const VeilHistory now = r.veil_history[pixel];
    const metal::float3 fresh = metal::float3(now.color.xyz);
    const u32 glass = kGlass ? u32(r.looks[pixel].glass) : 0u;
    metal::float3 color(0.0f);
    float count = 0.0f, mean = 0.0f, squares = 0.0f;
    bool moved = false;
    if ((f.flags & kFastHistory) != 0u && (f.flags & kFastSameAir) != 0u) {
        const Track track = r.tracks[pixel];
        float x = track.x, y = track.y;
        u32 taps = u32(track.taps) & kAllTaps;
        if (s.depth <= 0.0f || glass != 0u) {
            // The sky is as far away as it gets. A flat piece of glass shows an image of whatever it mirrors, which stands
            // still behind it, as far away as light has to travel.
            const Vec3 direction =
                camera_direction(f.camera, float(g.x) + 0.5f, float(g.y) + 0.5f, float(f.width), float(f.height));
            const Vec3 place = direction + (f.camera.position - f.previous_camera.position) * now.near;
            const FilmPoint film =
                camera_project(f.previous_camera, f.previous_camera.position + place, float(f.width), float(f.height));
            x = film.x;
            y = film.y;
            taps = film.depth > 0.0f ? kAllTaps : 0u;
        }
        moved = f_abs(x - float(g.x) - 0.5f) + f_abs(y - float(g.y) - 0.5f) > 0.01f;
        const Footprint p = footprint(x, y);
        const float unit = f.signal_scale / f.previous_signal_scale;
        float total = 0.0f;
        for (u32 k = 0; k < 4u; ++k) {
            const metal::int2 q = tap(p, k);
            if ((taps & (1u << k)) == 0u || q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            if (glass != 0u ? u32(r.previous_looks[index].glass) != glass
                            : s.depth <= 0.0f && r.previous_surfaces[index].depth > 0.0f)
                continue;
            const float w = tap_weight(p, k);
            const VeilHistory h = r.previous_veil_history[index];
            if (f_abs(h.near - now.near) > kVeilReach * f_max(h.near, now.near)) continue;  // something else has come in view
            color += metal::float3(h.color.xyz) * (w * unit);
            count += float(h.color.w) * w;
            mean += h.mean * (w * unit);
            squares += h.squares * (w * unit * unit);
            total += w;
        }
        if (total > 1e-3f) {
            color /= total;
            mean /= total;
            squares /= total;
            // The glow around a lamp moves with that, and not with what is seen behind it.
            const bool still = f.camera.position == f.previous_camera.position && f.camera.forward == f.previous_camera.forward;
            count = f_min(count / total, still && (f.flags & kFastSettled) != 0u ? kVeilMemory : kVeilMemoryOfChange);
        } else {
            count = 0.0f;
        }
    }
    // What pixels around show in this frame.
    float sum = 0.0f, sum2 = 0.0f, total = 0.0f, most = 0.0f;
    if (glass != 0u || count + float(f.veil_samples) < 8.0f) {
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
                const u32 index = u32(q.y) * f.width + u32(q.x);
                const float w = veil_alike(r, pixel, index);
                const metal::float3 c = metal::float3(r.veil[0][index].xyz);
                const float v = luminance(vec3(c.x, c.y, c.z));
                sum += w * v;
                sum2 += w * v * v;
                total += w;
                if (w > 0.0f) most = f_max(most, v);
            }
    }
    // A lamp that has moved out of a reflection stays behind in the history of what was next to it. Nothing that bright is
    // left around then. If nothing has moved, it was a rare bright path, which has to stay.
    if (glass != 0u && moved && mean > 2.0f * most) count = 0.0f;
    const float share = float(f.veil_samples) / (count + float(f.veil_samples));
    color = metal::mix(color, fresh, share);
    mean = f_lerp(mean, now.mean, share);
    squares = f_lerp(squares, now.squares, share);
    count += float(f.veil_samples);

    // Few samples say little about their noise. What pixels around differ by has to do then.
    float variance = f_max(squares - mean * mean, 0.0f);
    if (count < 8.0f) variance = f_max(variance, f_max(sum2 / total - sum * sum / (total * total), 0.0f));
    VeilHistory out;
    out.color = metal::half4(to_half(vec3(color.x, color.y, color.z), 1.0f), half(count));
    out.mean = mean;
    out.squares = squares;
    out.near = now.near;
    out.pad0 = 0.0f;
    r.veil_history[pixel] = out;
    r.veil[1][pixel] = metal::half4(out.color.xyz, to_half(f_sqrt(variance / count)));
}

kernel void fast_veil_wavelet(constant FastParams& f [[buffer(kFastBufParams)]],
                              constant FastBindings& r [[buffer(kFastBufBindings)]],
                              constant FastPass& pass [[buffer(kFastBufPass)]],
                              metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const metal::float4 c = metal::float4(r.veil[pass.source][pixel]);
    const float level = luminance(vec3(c.x, c.y, c.z));
    metal::float3 sum = c.xyz * 0.25f;
    float total = 0.25f, variance = c.w * c.w * 0.0625f;
    for (u32 k = 0; k < 8u; ++k) {
        const metal::int2 q = metal::int2(g) + kRing[k] * int(pass.step);
        if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
        const u32 index = u32(q.y) * f.width + u32(q.x);
        const metal::float4 v = metal::float4(r.veil[pass.source][index]);
        const float noise2 = c.w * c.w + v.w * v.w, gap = luminance(vec3(v.x, v.y, v.z)) - level;
        const float w = (k < 4u ? 0.0625f : 0.125f) * veil_alike(r, pixel, index) *
                        f_exp(-f_abs(gap) / (kVeilEdge * f_sqrt(noise2) + 1e-4f * level + 1e-9f));
        sum += v.xyz * w;
        total += w;
        variance += w * w * v.w * v.w;
    }
    sum /= total;
    r.veil[pass.source ^ 1u][pixel] =
        metal::half4(to_half(vec3(sum.x, sum.y, sum.z), 1.0f), to_half(f_sqrt(variance) / total));
}

// --- Outlines of lights ---------------------------------------------------------------------------

// Lights are bright enough for a sliver thinner than a pixel to matter, and no pixel centre may ever hit
// one. So every pixel that the outline of a light passes through gets the exact area that the light covers
// in it: `marks` adds up areas, and the pixel of the image, which is still free, adds up what the lights
// contribute. Both are fixed-point sums, so the order of the threads does not show. Two flags in `marks` say
// that the sums are not what the pixel shows: something hides a part of a light, another light included, or
// a light also reflects, so that its emission is not all there is to see.
SORA_CONSTANT float kAreaUnit = 16777216.0f;
SORA_CONSTANT u32 kPartlyHidden = 0x80000000u;
SORA_CONSTANT u32 kReflects = 0x40000000u;

// Brightest colour of all lights, which has the value 64 in half precision records.
static float brightest_light(constant FastParams& f) { return 64.0f / f.signal_scale; }

// The plane of a light, relative to the camera, and the depth at which the light ends.
struct LightPlane {
    Vec3 normal;  // as long as the light is large
    float size, height, farthest;
};
static LightPlane light_plane(constant FastParams& f, LightTriangle l) {
    const Vec3 corner = l.v0 - f.camera.position;
    LightPlane p;
    p.normal = l.area_normal;
    p.size = length(l.area_normal);
    p.height = dot(l.area_normal, corner);
    p.farthest = dot(corner, f.camera.forward) +
                 f_max(f_max(dot(l.edge1, f.camera.forward), dot(l.edge2, f.camera.forward)), 0.0f);
    return p;
}

// What the pixel centres around g say about a light that covers the pixel. kLightInDoubt: one of them shows something
// in front of the light, its own mesh included, or another light. That one may be behind: then it is seen beside
// this one, where only rays can tell the two apart. kLightUnseen: all of them show something in front.
SORA_CONSTANT u32 kLightSeen = 0u;
SORA_CONSTANT u32 kLightInDoubt = 1u;
SORA_CONSTANT u32 kLightUnseen = 2u;
static u32 look_around(constant FastParams& f, constant FastBindings& r, metal::int2 g, u32 light, u32 instance,
                       LightPlane plane) {
    bool doubt = false, seen = false;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const metal::int2 q = g + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const SurfacePoint s = r.surfaces[index];
            if (s.depth <= 0.0f) {
                seen = true;
                continue;
            }
            if (through_glass(s)) return kLightInDoubt;
            const u32 other = instance_of(s);
            if (other != instance && s.instance != other && r.instances[other].first_light != kNoLight)
                return kLightInDoubt;
            LightPlane p = plane;
#if SORA_MOTION
            // The surface was there at the time of its ray. Of its own mesh the light knows where it was then.
            const float t = r.tracks[index].shutter_t;
            if (t != kAnyTime) {
                if (other != instance) return kLightInDoubt;
                p = light_plane(f, light_at(r, light, t));
            }
#endif
            const float above = dot(p.normal, view_position(f.camera, f, q, s.depth)) - p.height;
            const bool in_front = s.depth < p.farthest && above > ray_offset(s.depth) * p.size;
            doubt = doubt || in_front;
            seen = seen || !in_front;
        }
    return !doubt ? kLightSeen : seen ? kLightInDoubt : kLightUnseen;
}

// 32 points that are spread over a pixel, one in each of as many rows and columns. Each belongs to one half of
// a step of the shutter interval. Two lights that cover the same one are in front of each other.
static_assert(kLightSteps == 16u, "two points for each step");
// Points i to i + 3; i is a multiple of four.
static void cover_points(u32 i, thread metal::float4& x, thread metal::float4& y) {
    const float x0 = unit_float(reverse_bits32(i)) + 1.0f / 64.0f, y0 = unit_float(sobol_dim1(i)) + 1.0f / 64.0f;
    x = x0 + metal::float4(0.0f, 0.5f, 0.25f, 0.75f);
    y = y0 + metal::float4(0.0f, 0.5f, 0.75f, 0.25f);
    y = metal::select(y, y - 1.0f, y >= 1.0f);
}

// Adds a light as it is at step `k` of `steps` to the rows `band`, `band` + `bands` and so on, and there to every
// kLightParts-th piece of kLightPiece pixels, from number `part` on.
static void mark_outline(constant FastParams& f, constant FastBindings& r, u32 light, u32 k, u32 steps, u32 band,
                         u32 bands, u32 part) {
    if ((kTextures || kCutouts || kSpots || kHidden) && !is_plain_light(r, r.light_items[light].instance)) return;
    const float share = 1.0f / float(steps);
    const LightTriangle l = light_at(r, light, (float(k) + 0.5f) * share);
    const Vec3 v0 = light_corner(l) - f.camera.position;
    if (dot(l.area_normal, v0) >= 0.0f) return;  // dark side
    const Vec3 corners[3] = {v0, v0 + l.edge1, v0 + l.edge2};
    // Clip against a plane just in front of the eye.
    const float near = 1e-3f;
    metal::float2 outline[4];
    u32 count = 0;
    float lowest = 1e30f, highest = -1e30f;
    for (u32 i = 0; i < 3u; ++i) {
        const Vec3 a = corners[i], b = corners[(i + 1u) % 3u];
        const float da = dot(a, f.camera.forward), db = dot(b, f.camera.forward);
        for (u32 end = 0; end < 2u; ++end) {
            if (end == 0u ? da < near : (da < near) == (db < near)) continue;
            const Vec3 p = end == 0u ? a : a + (b - a) * ((near - da) / (db - da));
            const FilmPoint film = camera_project(f.camera, f.camera.position + p, float(f.width), float(f.height));
            outline[count++] = metal::float2(film.x, film.y);
            lowest = f_min(lowest, film.y);
            highest = f_max(highest, film.y);
        }
    }
    if (count < 3u) return;
    float turn = 0.0f;  // twice the area, with a sign that tells which way the outline turns
    for (u32 i = 0; i < count; ++i) {
        const metal::float2 a = outline[i] - outline[0], b = outline[(i + 1u) % count] - outline[0];
        turn += a.x * b.y - a.y * b.x;
    }
    metal::float2 inwards[4];  // unit normals of the edges
    for (u32 i = 0; i < count; ++i) {
        const metal::float2 along = outline[(i + 1u) % count] - outline[i];
        const float size = metal::length(along);
        inwards[i] = size > 0.0f ? metal::float2(-along.y, along.x) * ((turn > 0.0f ? 1.0f : -1.0f) / size)
                                 : metal::float2(0.0f);
    }
    const u32 instance = r.light_items[light].instance;
    const LightPlane plane = light_plane(f, l);
    const Vec3 full = l.emission / brightest_light(f);
    const u32 reflects = f.max_bounces > 0u && scatters(r.materials[r.instances[instance].material]) ? kReflects : 0u;
    const u32 own_points = steps > 1u ? 3u << (2u * k) : 0xffffffffu;
    const u32 first_row = u32(f_max(lowest, 0.0f));
    for (float y = float(first_row + (band + bands - first_row % bands) % bands);
         y < f_min(highest, float(f.height)); y += float(bands)) {
        RowCrossing crossings[4];
        float lo = 1e30f, hi = -1e30f, inner_lo = 1e30f, inner_hi = -1e30f;
        u32 through = 0;  // edges that cross the whole row
        for (u32 i = 0; i < count; ++i) {
            const metal::float2 a = outline[i], b = outline[(i + 1u) % count];
            const RowCrossing c = cross_row(a.x, a.y - y, b.x, b.y - y);
            crossings[i] = c;
            if (c.height == 0.0f) continue;
            lo = f_min(lo, f_min(c.x0, c.x1));
            hi = f_max(hi, f_max(c.x0, c.x1));
            if (f_abs(c.height) < 1.0f) continue;
            ++through;
            inner_lo = f_min(inner_lo, f_max(c.x0, c.x1));
            inner_hi = f_max(inner_hi, f_min(c.x0, c.x1));
        }
        inner_lo = metal::ceil(inner_lo);
        inner_hi = f_floor(inner_hi);
        for (float x = f_floor(f_max(lo, 0.0f)); x < f_min(hi, float(f.width)); x += 1.0f) {
            const u32 piece = u32(x) / kLightPiece, ahead = (part + kLightParts - piece % kLightParts) % kLightParts;
            if (ahead > 0u) {  // on to the next one
                x = float((piece + ahead) * kLightPiece) - 1.0f;
                continue;
            }
            // Between two edges that cross the whole row lie pixels that are covered entirely. Their centres show
            // the light already, unless it is there for a part of the time only.
            const bool whole = through == 2u && x >= inner_lo && x < inner_hi;
            if (whole && steps == 1u) {
                x = f_min(inner_hi, float((piece + 1u) * kLightPiece)) - 1.0f;
                continue;
            }
            float area = 0.0f;
            for (u32 i = 0; i < count && !whole; ++i)
                area += crossing_area({crossings[i].height, crossings[i].x0 - x, crossings[i].x1 - x});
            area = whole ? share : f_abs(area) * share;
            const u32 units = u32(area * kAreaUnit + 0.5f);
            if (units == 0u) continue;
            const metal::int2 g = metal::int2(int(x), int(y));
            const u32 pixel = u32(g.y) * f.width + u32(g.x);
            device atomic_uint* mark = (device atomic_uint*)&r.marks[pixel];
            device atomic_uint* sum = (device atomic_uint*)&r.linear[pixel];
            if ((atomic_load_explicit(mark, memory_order_relaxed) & kPartlyHidden) != 0u) continue;  // no use any more
            const u32 view = look_around(f, r, g, light, instance, plane);
            // A light that moves is drawn wherever it is, behind a wall as well. There the pixel is like any other.
            if (steps > 1u && view == kLightUnseen) continue;
            Vec3 color = full;
            if (kFog) {
                const Vec3 direction = camera_direction(f.camera, x + 0.5f, y + 0.5f, float(f.width), float(f.height));
                const float distance = f_clamp(plane.height / dot(plane.normal, direction), 0.0f, 1e30f);
                const float passed = fog_transmittance(f.fog, f.camera.position, direction, distance);
                color = color * passed;
                if (f.max_bounces > 0u)
                    color = color + f.fog.scatter_albedo * f.fog.inscatter_radiance * ((1.0f - passed) / brightest_light(f));
            }
            atomic_fetch_add_explicit(mark, units, memory_order_relaxed);
            atomic_fetch_add_explicit(sum, u32(area * color.x * kAreaUnit + 0.5f), memory_order_relaxed);
            atomic_fetch_add_explicit(sum + 1, u32(area * color.y * kAreaUnit + 0.5f), memory_order_relaxed);
            atomic_fetch_add_explicit(sum + 2, u32(area * color.z * kAreaUnit + 0.5f), memory_order_relaxed);

            // Whichever of two lights comes second finds the points that the other one has covered. Neighbours share
            // an edge and nothing else, so a point that is almost on it counts for neither.
            u32 covered = whole ? own_points : 0u;
            for (u32 i = 0; i < 32u; i += 4u) {
                if (whole || (own_points >> i & 15u) == 0u) continue;
                metal::float4 px, py;
                cover_points(i, px, py);
                metal::bool4 inside(true);
                for (u32 e = 0; e < count; ++e)
                    inside = inside && inwards[e].x * (px + (x - outline[e].x)) +
                                               inwards[e].y * (py + (y - outline[e].y)) > 1e-3f;
                const metal::uint4 bits = metal::select(metal::uint4(0u), metal::uint4(1u, 2u, 4u, 8u), inside);
                covered |= (bits.x | bits.y | bits.z | bits.w) << i;
            }
            covered &= own_points;
            const u32 before =
                metal::atomic_fetch_or_explicit((device atomic_uint*)&r.edges[pixel], covered, memory_order_relaxed);
            u32 flags = reflects;
            if ((before & covered) != 0u || view != kLightSeen) flags |= kPartlyHidden;
            if (flags != 0u) metal::atomic_fetch_or_explicit(mark, flags, memory_order_relaxed);
        }
    }
}

// The pixels of a light are shared among several threads, or a large one would keep the GPU waiting. One that moves is
// drawn at every step, inside and out, by as many threads each.
kernel void fast_mark_lights(constant FastParams& f [[buffer(kFastBufParams)]],
                             constant FastBindings& r [[buffer(kFastBufBindings)]],
                             metal::uint2 g [[thread_position_in_grid]]) {
#if SORA_MOTION
    const u32 steps = moves(r.instances[r.light_items[g.x / kLightParts].instance]) ? kLightSteps : 1u;
    const u32 step = g.y / f.light_bands;
    if (step < steps)
        mark_outline(f, r, g.x / kLightParts, step, steps, g.y % f.light_bands, f.light_bands, g.x % kLightParts);
#else
    mark_outline(f, r, g.x / kLightParts, 0u, 1u, g.y, f.light_bands, g.x % kLightParts);
#endif
}

// --- Resolve --------------------------------------------------------------------------------------

static Vec3 emitted(Material m, bool front) { return front ? m.emission : vec3(0.0f); }

// Does a normal map turn the shading normals of this instance? Then they say nothing of where its edges are.
static bool is_bumpy(constant FastBindings& r, u32 instance) {
    return kNormalMaps && r.materials[r.instances[instance].material].normal_tex != kNoTexture;
}

static bool neighbours_differ(constant FastParams& f, constant FastBindings& r, metal::uint2 g, SurfacePoint s) {
    const bool bumpy = s.depth > 0.0f && is_bumpy(r, instance_of(s));
    const Vec3 normal = unpack_normal(bumpy ? s.geometric_normal : s.shading_normal);
    const ViewAlong along = view_along(f.camera, f, metal::int2(g), unpack_normal(s.geometric_normal));
    const float place = s.depth * along.centre;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const metal::int2 q = metal::int2(g) + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const SurfacePoint other = r.surfaces[u32(q.y) * f.width + u32(q.x)];
            if (other.instance != s.instance) return true;
            if (kGlass && r.looks[u32(q.y) * f.width + u32(q.x)].glass != r.looks[g.y * f.width + g.x].glass) return true;
            if (s.depth <= 0.0f) continue;
            const u32 packed = bumpy ? other.geometric_normal : other.shading_normal;
            if (packed != (bumpy ? s.geometric_normal : s.shading_normal) && dot(unpack_normal(packed), normal) < 0.9f)
                return true;
            if (f_abs(distance_along(along, float(dx), float(dy), other.depth) - place) > 0.02f * s.depth) return true;
        }
    return false;
}

// Filtered light of a pixel in units of radiance.
struct SurfaceLight {
    Vec3 diffuse, specular;
};
static SurfaceLight surface_light(constant FastParams& f, device const FilteredSignal& s) {
    const float unit = 1.0f / f.signal_scale;
    return {from_half(metal::half3(s.diffuse.xyz), unit), from_half(metal::half3(s.specular.xyz), unit)};
}
static Vec3 reflected(Remodulation scale, SurfaceLight light) {
    return scale.diffuse * light.diffuse + scale.specular * light.specular;
}
static Remodulation remodulation_at(constant FastParams& f, constant FastBindings& r, metal::int2 g, SurfacePoint s,
                                    Material m) {
    Remodulation scale = remodulation(m, dot(unpack_normal(s.shading_normal), direction_to_eye(f, r, g, s)));
    if (kLooks) {
        const Vec3 weight = from_half(r.looks[u32(g.y) * f.width + u32(g.x)].weight, 1.0f);
        scale.diffuse = scale.diffuse * weight;
        scale.specular = scale.specular * weight;
    }
    return scale;
}
// What a pixel shows without any light on its surface.
static Vec3 shown_at(constant FastParams& f, constant FastBindings& r, u32 pixel, SurfacePoint s) {
    if (kLooks) return from_half(r.looks[pixel].shown, 1.0f / f.signal_scale);
    if (s.depth <= 0.0f) return f.environment;
    return emitted(r.materials[r.instances[instance_of(s)].material], (s.instance & kSeenFromFront) != 0u);
}

// The filtered veil at a pixel, in units of radiance; and the one in front of something at `depth` in it, zero for the
// sky, which is that of whichever pixel around shows something at the most similar depth.
static Vec3 veil_at(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, u32 pixel) {
    return from_half(r.veil[pass.source][pixel].xyz, 1.0f / f.signal_scale);
}
static Vec3 veil_before(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, metal::int2 g,
                        float depth) {
    const float near = depth > 0.0f ? 1.0f / depth : 0.0f;
    float best = 1e30f;
    u32 pixel = u32(g.y) * f.width + u32(g.x);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const metal::int2 q = g + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const float other = r.surfaces[index].depth;
            const float gap = f_abs((other > 0.0f ? 1.0f / other : 0.0f) - near) + 1e-6f * float(dx * dx + dy * dy);
            if (gap < best) {
                best = gap;
                pixel = index;
            }
        }
    return veil_at(f, r, pass, pixel);
}

// Writes pixels that show one surface and queues the others. Also tells the next frame how many samples
// the pixel could still use.
kernel void fast_resolve(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         constant FastPass& pass [[buffer(kFastBufPass)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         threadgroup atomic_uint& group_total [[threadgroup(0)]],
                         threadgroup u32& group_base [[threadgroup(1)]],
                         u32 lane [[thread_index_in_threadgroup]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const SurfacePoint s = r.surfaces[pixel];
    Vec3 color = shown_at(f, r, pixel, s);
    if (kVeil) color = color + veil_at(f, r, pass, pixel);
    float needed = 0.0f;
    if (s.depth > 0.0f) {
        const Material m = material_of(r, s, pixel);
        const Remodulation scale = remodulation_at(f, r, metal::int2(g), s, m);
        color = color + reflected(scale, surface_light(f, r.signals[pass.source][pixel]));
        // One sample would leave the variance times the number of samples behind the filter.
        const metal::float2 deviation = metal::float2(r.deviations[pass.source][pixel]);
        const float unit = 1.0f / ((luminance(color) + 0.01f) * f.signal_scale);
        const float diffuse = luminance(scale.diffuse), specular = luminance(scale.specular);
        const metal::float2 relative = deviation * metal::float2(diffuse, specular) * unit;
        const HistoryCounts n = r.counts[pixel];
        const metal::float2 count(float(n.diffuse_a) + float(n.diffuse_b), float(n.specular_a) + float(n.specular_b));
        const metal::float2 memory(2.0f * kDiffuseMemory, 2.0f * specular_memory(filter_roughness(
                                                         m, dot(unpack_normal(s.shading_normal), direction_to_eye(f, r, metal::int2(g), s)))));
        const metal::float2 missing =
            relative * relative * count / (3.0f * metal::float2(kGoodDiffuse, kGoodSpecular)) -
            metal::min(count, memory);
        needed = metal::max(missing.x, missing.y);
        // A reflection that has lost its history gets a few samples whatever its noise looks like: so few
        // samples do not know about the bright ones they have missed.
        if (specular > 0.05f * diffuse) needed = f_max(needed, kReflectionSamples - count.y);
        needed = f_clamp(needed, 0.0f, float(f.spp) + kMaxExtraSamples);
    }
    const bool differ = neighbours_differ(f, r, g, s);
    u32 mark = r.marks[pixel];
    // A light that fills the pixel, in one piece or in several, is a surface like any other.
    if (!differ && f_abs(float(mark & ~kReflects) / kAreaUnit - 1.0f) < 1e-3f) mark = 0u;
    if (mark == 0u) r.linear[pixel] = color;
    r.needed[pixel] = pack_needed(needed, !differ);
    const bool edge = mark != 0u || differ;
    const u32 at = append({&group_total, &group_base, lane}, &counters[kEdgeCount], edge ? 1u : 0u);
    if (edge) r.edges[at] = pixel;
}

kernel void fast_prepare_edges(device FastCounters& c [[buffer(kFastBufCounters)]]) {
    c.edge_groups[0] = (c.edge_count * kEdgeThreads + kGroupSize - 1u) / kGroupSize;
    c.edge_groups[1] = c.edge_groups[2] = 1u;
}

// Filtered light for a surface point inside pixel g, taken from the nearby pixel centres that show
// the same surface. `at` is relative to the camera.
static bool gather(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, metal::int2 g, float x,
                   float y, u32 instance, Surface s, Vec3 at, float depth, int radius, thread SurfaceLight& out) {
    float total = 0.0f;
    out.diffuse = out.specular = vec3(0.0f);
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
            const metal::int2 q = g + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const SurfacePoint other = r.surfaces[index];
            if (other.instance != instance) continue;
            const bool bumpy = is_bumpy(r, instance & ~(kSeenFromFront | kThroughGlass));
            const float cosine = bumpy ? dot(unpack_normal(other.geometric_normal), s.ng)
                                       : dot(unpack_normal(other.shading_normal), s.ns);
            if (cosine < 0.8f || !on_same_plane(at, s.ng, seen_position(f.camera, f, r.points, q, other), depth, 0.02f))
                continue;
            const float ex = float(q.x) + 0.5f - x, ey = float(q.y) + 0.5f - y;
            const float w = f_exp(-(ex * ex + ey * ey) * 1.5f + 32.0f * (cosine - 1.0f));
            const SurfaceLight c = surface_light(f, r.signals[pass.source][index]);
            out.diffuse = out.diffuse + c.diffuse * w;
            out.specular = out.specular + c.specular * w;
            total += w;
        }
    if (total <= 0.0f) return false;
    out.diffuse = out.diffuse / total;
    out.specular = out.specular / total;
    return true;
}

// Light at a surface point that no pixel centre around shows, which leaves no filtered light to take: a
// path of two scattering events. Such places are slivers, so its noise hardly matters.
static Vec3 shade(constant FastParams& f, constant FastBindings& r, Tlas tlas, Surface s, Vec3 wo, float t, u32 key,
                  thread u32& path_rays, thread u32& shadow_rays) {
    Vec3 sum = vec3(0.0f), throughput = vec3(1.0f);
    for (u32 depth = 0; depth < metal::min(f.max_bounces, 2u); ++depth) {
        const Material m = r.materials[s.material];
        if (!scatters(m)) break;
        const FastPoint x = fast_point(s.position, s.ng, s.ns, wo, m);
        const u32 dim = depth * 4u;
        const LightPick c = choose_light(f, r, x, kExtraCandidates, kLightShare, path_sample(key, dim),
                                           path_sample(key, dim + 1u), t);
        if (c.light != kNoLight) {
            const LightTriangle l = light_at(r, c.light, t);
            const LightContribution value = light_contribution(x, l, c.b1, c.b2, kLightShare);
            ++shadow_rays;
            if (visible(tlas, x.origin, value.direction, value.distance, t))
                sum = sum + throughput * (diffuse_color(m) * value.diffuse + value.specular) * l.emission * c.weight;
        }
        const Vec3 wi = sample_direction(x.brdf, path_sample(key, dim + 2u).x, path_sample(key, dim + 3u));
        const Vec3 direction = to_world(x.basis, wi);
        if (!(x.brdf.wo.z > 0.0f && wi.z > 0.0f && dot(s.ng, direction) > 0.0f)) break;
        const BrdfTerms terms = eval_brdf_terms(m, x.brdf, wi);
        if (!(terms.pdf > 0.0f)) break;
        throughput = throughput * (diffuse_color(m) * terms.diffuse + terms.specular) * (wi.z / terms.pdf);
        const RayHit hit = trace_closest(tlas, x.origin, direction, t);
        ++path_rays;
        if (hit.instance == kNoHit) return sum + throughput * f.environment;
        wo = -direction;
        s = surface_at(r, hit, wo, t);
        if (s.cos_front > 0.0f && s.first_light != kNoLight)
            sum = sum + throughput * r.materials[s.material].emission *
                            light_share_of_brdf(terms.pdf, light_pdf_of_hit(r, s, hit), kLightShare);
    }
    return sum;
}

// Does a pixel centre show a light whose outline fast_mark_lights() has drawn?
static bool shows_drawn_light(constant FastBindings& r, u32 instance, bool front) {
    return front && r.instances[instance].first_light != kNoLight && is_plain_light(r, instance);
}
static bool shows_drawn_light(constant FastBindings& r, SurfacePoint s) {
    return !through_glass(s) && shows_drawn_light(r, instance_of(s), (s.instance & kSeenFromFront) != 0u);
}

// What is seen beside the lights in a pixel on their outline, if all pixel centres around that do not
// show a light show one and the same surface.
static bool light_behind(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, metal::int2 g,
                         thread Vec3& color) {
    float total = 0.0f;
    SurfacePoint first;
    metal::int2 first_at;
    color = vec3(0.0f);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const metal::int2 q = g + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const u32 index = u32(q.y) * f.width + u32(q.x);
            const SurfacePoint s = r.surfaces[index];
            Vec3 c = shown_at(f, r, index, s);
            if (s.depth > 0.0f) {
                const Material m = material_of(r, s, index);
                if (kLooks ? shows_drawn_light(r, s) : !is_black(emitted(m, (s.instance & kSeenFromFront) != 0u))) continue;
                const Vec3 light = reflected(remodulation_at(f, r, q, s, m), surface_light(f, r.signals[pass.source][index]));
                c = kLooks ? c + light : light;
            }
            if (kVeil) c = c + veil_at(f, r, pass, index);
            if (total == 0.0f) {
                first = s;
                first_at = q;
            } else if (s.instance != first.instance ||
                       (s.depth > 0.0f &&
                        !same_surface(seen_position(f.camera, f, r.points, first_at, first), first, first.depth,
                                      seen_position(f.camera, f, r.points, q, s), s, first.instance))) {
                return false;
            }
            const float w = f_exp(-1.5f * float(dx * dx + dy * dy));
            color = color + c * w;
            total += w;
        }
    if (total == 0.0f) return false;
    color = color / total;
    return true;
}

// What the threads that share a pixel on an edge have to know of each other.
struct EdgePixel {
    Vec3 lights, behind;  // light sources, and what is seen beside them where no ray is needed
    float covered;        // by light sources
    u32 count;            // of rays
    bool exact;
};
struct EdgeSum {
    Vec3 color;
    float count;
};

// Does the centre of this pixel or of one around it show a light?
static bool light_nearby(constant FastParams& f, constant FastBindings& r, u32 pixel) {
    const metal::int2 g(int(pixel % f.width), int(pixel / f.width));
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const metal::int2 q = g + metal::int2(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= int(f.width) || q.y >= int(f.height)) continue;
            const SurfacePoint s = r.surfaces[u32(q.y) * f.width + u32(q.x)];
            if (s.depth > 0.0f && r.instances[instance_of(s)].first_light != kNoLight) return true;
        }
    return false;
}

static EdgePixel edge_pixel(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, u32 pixel) {
    EdgePixel e;
    const u32 mark = r.marks[pixel];
    e.lights = e.behind = vec3(0.0f);
    e.covered = 0.0f;
    // With a flag it is much more. So it may be without one where lights are in front of each other.
    e.exact = mark != 0u && float(mark) <= 1.001f * kAreaUnit;
    if (e.exact) {
        const Vec3 sum = r.linear[pixel];
        e.covered = f_min(float(mark) / kAreaUnit, 1.0f);
        e.lights = vec3(float(float_bits(sum.x)), float(float_bits(sum.y)), float(float_bits(sum.z))) *
                   (brightest_light(f) / kAreaUnit);
        const metal::int2 g(int(pixel % f.width), int(pixel / f.width));
        e.count = 0u;
        if (e.covered > 0.999f || light_behind(f, r, pass, g, e.behind)) return e;
    }
#if SORA_MOTION
    e.count = kMovingEdgeRays;  // motion blur makes coverage noisier than an edge does
#else
    e.count = mark != 0u || light_nearby(f, r, pixel) ? kLightEdgeRays : kEdgeRays;
#endif
    if (mark != 0u && !e.exact) e.count = kOutlineRays;
    return e;
}

// What one ray through a pixel on an edge shows, in scenes with a PixelLook. `counted` tells that it is a light whose part
// of the pixel is known; with `exact` those do not count.
static Vec3 edge_light(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, Tlas tlas, metal::uint2 g,
                       float x, float y, float t, Vec3 direction, bool exact, u32 number, thread bool& counted,
                       thread u32& path_rays, thread u32& shadow_rays) {
    const u32 pixel = g.y * f.width + g.x;
    // Of the rays through a pixel as many find a surface that is there in part as should.
    HoleKey hole = hole_key(pixel, kEdgeRay + (f.frame & 0xffffffu), 0u);
    hole.shift = unit_float(number * 0x9e3779b9u);
    NoBranches none;
    const Sight sight = look_along(f, r, tlas, direction, t, false, hole, none);
    path_rays += sight.events + 1u;
    const bool lit = sight.hit.instance != kNoHit;
    const bool front = lit && sight.surface.cos_front > 0.0f, bent = kGlass && sight.events > 0u;
    counted = exact && lit && !bent && shows_drawn_light(r, sight.hit.instance, front);
    if (counted) return vec3(0.0f);
    const float depth = lit ? sight.distance * dot(direction, f.camera.forward) : 0.0f;
    Vec3 color = sight.shown;
    if (kVeil) color = color + veil_before(f, r, pass, metal::int2(g), depth);
    if (!lit || is_black(sight.weight) || !scatters(sight.material)) return color;
    const Surface s = sight.surface;
    const u32 instance = sight.hit.instance | (front ? kSeenFromFront : 0u) | (bent ? kThroughGlass : 0u);
    const Vec3 at = s.position - f.camera.position;
    SurfaceLight light;
    if (gather(f, r, pass, metal::int2(g), x, y, instance, s, at, depth, 1, light) ||
        gather(f, r, pass, metal::int2(g), x, y, instance, s, at, depth, 3, light))
        return color + sight.weight * reflected(remodulation(sight.material, dot(s.ns, -sight.direction)), light);
    RayCounts rays = {0u, 0u};
    const u32 key = pcg3d(pixel, f.frame * kOutlineRays + number, f.seed).z;
    float reach;
    const Vec3 found = follow_path(f, r, tlas, true, sight.hit, 1u, metal::min(f.max_bounces, 2u) + 1u, sight.origin, sight.direction,
                                   sight.medium, key, hole, t, rays, reach);
    path_rays += rays.path;
    shadow_rays += rays.shadow;
    return color + sight.weight * found;
}

// Pixels on an edge. What lights cover of them is known exactly. The rest is sampled with primary rays
// alone, which are cheap, and each hit is lit by the already filtered light of its own surface. No ray is
// needed where a single surface is behind the lights. The rays of one pixel are divided among
// kEdgeThreads threads: there are not enough such pixels to keep the GPU busy otherwise.
kernel void fast_edges(constant FastParams& f [[buffer(kFastBufParams)]],
                       constant FastBindings& r [[buffer(kFastBufBindings)]],
                       constant FastPass& pass [[buffer(kFastBufPass)]],
                       Tlas tlas [[buffer(kFastBufTlas)]],
                       device atomic_uint* counters [[buffer(kFastBufCounters)]],
                       threadgroup EdgePixel* pixels [[threadgroup(0)]],
                       threadgroup EdgeSum* sums [[threadgroup(1)]],
                       u32 lane [[thread_index_in_threadgroup]],
                       u32 i [[thread_position_in_grid]]) {
    const u32 entry = i / kEdgeThreads, first = i % kEdgeThreads, slot = lane / kEdgeThreads;
    const bool valid = entry < atomic_load_explicit(&counters[kEdgeCount], memory_order_relaxed);
    const u32 pixel = valid ? r.edges[entry] : 0u;
    if (first == 0u && valid) pixels[slot] = edge_pixel(f, r, pass, pixel);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const EdgePixel e = pixels[slot];

    u32 path_rays = 0, shadow_rays = 0;
    EdgeSum sum = {vec3(0.0f), 0.0f};
    if (valid && e.count > 0u) {
        const metal::uint2 g(pixel % f.width, pixel / f.width);
        const Sample2 place = frame_sample(f, g, kDimCoverage), clock = frame_sample(f, g, kDimSurfaceTime);
        const Sample3 start = {place.x, place.y, clock.x};
        for (u32 k = first; k < e.count; k += kEdgeThreads) {
            const Sample3 u = sample_in_pixel(start, k);
            const float x = float(g.x) + u.x, y = float(g.y) + u.y, t = u.z;
            const Vec3 direction = camera_direction(f.camera, x, y, float(f.width), float(f.height));
            if (kLooks) {
                bool counted = false;
                const Vec3 color = edge_light(f, r, pass, tlas, g, x, y, t, direction, e.exact, k, counted, path_rays,
                                              shadow_rays);
                if (counted) continue;
                sum.color = sum.color + color;
                sum.count += 1.0f;
                continue;
            }
            const RayHit hit = trace_closest(tlas, f.camera.position, direction, t);
            ++path_rays;
            if (hit.instance == kNoHit) {
                sum.color = sum.color + f.environment;
                sum.count += 1.0f;
                continue;
            }
            const Surface s = surface_at(r, hit, -direction, t);
            const Material m = r.materials[s.material];
            const Vec3 emission = emitted(m, s.cos_front > 0.0f);
            if (e.exact && !is_black(emission)) continue;  // counted already
            sum.color = sum.color + emission;
            sum.count += 1.0f;
            if (!scatters(m)) continue;
            const u32 instance = hit.instance | (s.cos_front > 0.0f ? kSeenFromFront : 0u);
            const Vec3 at = s.position - f.camera.position;
            const float depth = dot(at, f.camera.forward);
            SurfaceLight light;
            if (gather(f, r, pass, metal::int2(g), x, y, instance, s, at, depth, 1, light) ||
                gather(f, r, pass, metal::int2(g), x, y, instance, s, at, depth, 3, light)) {
                sum.color = sum.color + reflected(remodulation(m, dot(s.ns, -direction)), light);
            } else {
                const u32 key = pcg3d(pixel, f.frame * kOutlineRays + k, f.seed).z;
                sum.color = sum.color + shade(f, r, tlas, s, -direction, t, key, path_rays, shadow_rays);
            }
        }
    }
    sums[lane] = sum;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (first == 0u && valid) {
        for (u32 k = 1; k < kEdgeThreads; ++k) {
            sum.color = sum.color + sums[lane + k].color;
            sum.count += sums[lane + k].count;
        }
        Vec3 behind = e.behind;
        if (e.count > 0u) behind = sum.count > 0.0f ? sum.color / sum.count : e.lights / f_max(e.covered, 1e-3f);
        r.linear[pixel] = e.lights + behind * (1.0f - e.covered);
        if (kVeil) r.linear[pixel] = Vec3(r.linear[pixel]) + veil_at(f, r, pass, pixel) * e.covered;
    }
    path_rays = metal::simd_sum(path_rays);
    shadow_rays = metal::simd_sum(shadow_rays);
    if (metal::simd_is_first() && path_rays + shadow_rays > 0u) {
        atomic_fetch_add_explicit(&counters[kPathRays], path_rays, memory_order_relaxed);
        atomic_fetch_add_explicit(&counters[kShadowRays], shadow_rays, memory_order_relaxed);
    }
}
