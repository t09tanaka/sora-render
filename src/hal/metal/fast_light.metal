// Fast pipeline, first half: G-buffer, direct light with reservoir reuse, and indirect light by path
// tracing. Every estimate here is unbiased; all filtering happens in fast_filter.metal.

// --- G-buffer -------------------------------------------------------------------------------------

static bool same_surface(SurfacePosition p, SurfaceIdentity id, SurfacePosition q, SurfaceIdentity other,
                         u32 instance) {
    if (q.depth <= 0.0f || other.instance != instance) return false;
    if (((id.material ^ other.material) & kSeenFromFront) != 0u) return false;
    const Vec3 n = unpack_normal(id.geometric_normal);
    return on_same_plane(p.position, n, q.position, p.depth, 0.01f) &&
           dot(unpack_normal(id.shading_normal), unpack_normal(other.shading_normal)) > 0.9f;
}

kernel void fast_gbuffer(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         Tlas tlas [[buffer(kFastBufTlas)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const float width = float(f.width), height = float(f.height);
    const Vec3 direction = camera_direction(f.camera, float(g.x) + 0.5f, float(g.y) + 0.5f, width, height);
    const float t = screen_sample(f, g, f.frame, kDimShutter).x;
    const RayHit hit = trace_closest(tlas, f.camera.position, direction, t);

    SurfacePosition position;
    SurfaceIdentity identity;
    SurfaceMaterial material;
    SurfaceMotion motion;
    Track track;
    position.position = direction;  // where the ray left to
    position.depth = 0.0f;
    identity.shading_normal = identity.geometric_normal = 0u;
    identity.instance = kNoHit;
    identity.material = 0u;
    material.albedo = vec3(0.0f);
    material.roughness_metallic = 0u;
    motion.x = float(g.x) + 0.5f;
    motion.y = float(g.y) + 0.5f;
    motion.previous_depth = 0.0f;
    motion.shutter_t = kAnyTime;
    track.nearest = kNoHit;
    track.taps = 0u;
    track.samples = track.wanted = 0.0f;

    if (hit.instance != kNoHit) {
        const Surface s = surface_at(r, hit, -direction, t);
        const Material m = r.materials[s.material];
        position.position = s.position;
        position.depth = dot(s.position - f.camera.position, f.camera.forward);
        identity.shading_normal = pack_normal(s.ns);
        identity.geometric_normal = pack_normal(s.ng);
        identity.instance = hit.instance;
        identity.material = s.material | (s.cos_front > 0.0f ? kSeenFromFront : 0u);
        material.albedo = m.base_color;
        material.roughness_metallic = pack_unorm16x2(m.roughness, m.metallic);

        if (moves(r.instances[hit.instance])) motion.shutter_t = t;
        const PreviousTransform before = r.previous_transforms[hit.instance];
        if ((f.flags & kFastHistory) != 0u && before.instance != kNoHit) {
            SurfacePosition old = position;
            old.position = transform_point(lerp(before.open, before.close, t), s.object_position);
            const FilmPoint film = camera_project(f.previous_camera, old.position, width, height);
            old.depth = film.depth;
            if (film.depth > 0.0f) {
                motion.x = film.x;
                motion.y = film.y;
                motion.previous_depth = film.depth;
                const int x0 = int(f_floor(film.x - 0.5f)), y0 = int(f_floor(film.y - 0.5f));
                const float fx = film.x - 0.5f - float(x0), fy = film.y - 0.5f - float(y0);
                float best = 0.0f, total = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    const int x = x0 + (k & 1), y = y0 + (k >> 1);
                    if (x < 0 || y < 0 || x >= int(f.width) || y >= int(f.height)) continue;
                    const u32 q = u32(y) * f.width + u32(x);
                    if (!same_surface(old, identity, r.previous_positions[q], r.previous_identities[q],
                                      before.instance))
                        continue;
                    const float weight = ((k & 1) != 0 ? fx : 1.0f - fx) * ((k >> 1) != 0 ? fy : 1.0f - fy);
                    const Accumulated h = r.previous_history[q];
                    track.taps |= 1u << u32(k);
                    track.samples += weight * (h.diffuse.count_a + h.diffuse.count_b);
                    total += weight;
                    if (weight >= best) {
                        best = weight;
                        track.nearest = q;
                    }
                }
                track.samples = total > 1e-3f ? track.samples / total : 0.0f;
                if (total <= 1e-3f) track.taps = 0u;
            }
        }
        if ((f.flags & kFastDenoise) != 0u && scatters(m)) {
            float needed = float(f.fresh_samples);
            if (track.taps != 0u) {
                const Demand left = r.previous_demand[track.nearest];
                needed = f_min(f_max(left.diffuse / kGoodVariance - track.samples,
                                     left.specular / kGoodVariance - 2.0f * kSpecularMemory),
                               kMaxExtraSamples);
            }
            track.wanted = f_max(needed - float(f.spp), 0.0f);
        }
    }
    r.positions[pixel] = position;
    r.identities[pixel] = identity;
    r.surface_materials[pixel] = material;
    r.motion[pixel] = motion;
    r.tracks[pixel] = track;
    r.marks[pixel] = 0u;
    const u32 wanted = u32(metal::simd_sum(track.wanted));
    if (metal::simd_is_first() && wanted > 0u)
        atomic_fetch_add_explicit(&counters[kWantedSamples], wanted, memory_order_relaxed);
}

// --- Direct light ---------------------------------------------------------------------------------

static PathSlot empty_slot(u32 pixel, u32 sample) {
    PathSlot s;
    s.diffuse = s.specular = s.specular_weight = s.arrived = vec3(0.0f);
    s.diffuse_weight = s.specular_nearness = s.first_nearness = s.shutter_t = 0.0f;
    s.pixel = pixel;
    s.sample = sample;
    return s;
}

static float target_at(ShadingPoint x, LightTriangle l, Reservoir s) {
    return light_contribution(x, l, s.b1, s.b2, kLightShare).target;
}

// Fresh candidates, merged with what the same surface point kept from the previous frame.
kernel void fast_reservoirs(constant FastParams& f [[buffer(kFastBufParams)]],
                            constant FastBindings& r [[buffer(kFastBufBindings)]],
                            metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x, pixels = f.width * f.height;
    const SurfacePosition p = r.positions[pixel];
    if (p.depth <= 0.0f || f.light_count == 0u) {
        for (u32 chain = 0; chain < 2u; ++chain) r.initial_reservoirs[chain * pixels + pixel] = empty_reservoir(0.0f);
        return;
    }
    const SurfaceIdentity id = r.identities[pixel];
    const ShadingPoint x = stored_point(r, p, id, f.camera.position);
    const float candidates = float(kLightCandidates);
    const Track track = r.tracks[pixel];
    const bool reuse = (f.flags & kFastTemporalReuse) != 0u && track.nearest != kNoHit;
    ShadingPoint old = x;
    if (reuse)
        old = stored_point(r, r.previous_positions[track.nearest], r.previous_identities[track.nearest],
                           f.previous_camera.position);

    for (u32 chain = 0; chain < 2u; ++chain) {
        const u32 sample = f.first_sample + chain;
        const float t = path_time(f, r, g, pixel, sample);
        const LightChoice fresh = choose_light(f, r, x, kLightCandidates, screen_sample(f, g, sample, kDimLightPick),
                                               screen_sample(f, g, sample, kDimLightPoint), t);
        Reservoir kept = empty_reservoir(t);
        kept.light = fresh.light;
        kept.b1 = fresh.b1;
        kept.b2 = fresh.b2;
        kept.weight = fresh.weight;
        kept.target = fresh.value.target;
        kept.count = candidates;
        if (reuse) {
            const Reservoir before = r.previous_reservoirs[chain * pixels + track.nearest];
            const float count = f_min(before.count, kReservoirCap);
            if (count > 0.0f) {
                const float u = path_sample(pixel ^ (sample * 0x9e3779b9u), kDimReuse + chain).x;
                Selection s = begin_selection(u);
                float mine = 0.0f, theirs = 0.0f;
                if (fresh.light != kNoLight) {
                    const float there = target_at(old, light_at(r, fresh.light, t), kept);
                    mine = mis_balance(candidates * kept.target, count * there) * kept.target * kept.weight;
                }
                float target = 0.0f;
                if (before.light != kNoLight) {
                    // Both weights have to judge a sample by the same light, or they would not add up to
                    // one after it has moved or dimmed. So the stored target is of no use here.
                    const LightTriangle l = light_at(r, before.light, t);
                    target = target_at(x, l, before);
                    theirs =
                        mis_balance(count * target_at(old, l, before), candidates * target) * target * before.weight;
                }
                s = select(s, mine);
                s = select(s, theirs);
                if (s.taken) {
                    kept.light = before.light;
                    kept.b1 = before.b1;
                    kept.b2 = before.b2;
                    kept.target = target;
                }
                kept.weight = contribution_weight(s.sum, kept.target);
                kept.count = candidates + count;
            }
        }
        r.initial_reservoirs[chain * pixels + pixel] = kept;
    }
}

// Reuse across neighbouring pixels of the same frame.
kernel void fast_spatial(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x, pixels = f.width * f.height;
    const SurfacePosition p = r.positions[pixel];
    const SurfaceIdentity id = r.identities[pixel];
    const bool reuse = p.depth > 0.0f && f.light_count > 0u && (f.flags & kFastSpatialReuse) != 0u;
    ShadingPoint x;
    if (reuse) x = stored_point(r, p, id, f.camera.position);

    for (u32 chain = 0; chain < 2u; ++chain) {
        const Reservoir own = r.initial_reservoirs[chain * pixels + pixel];
        Reservoir kept = own;
        if (reuse) {
            const float t = own.shutter_t;
            LightTriangle own_light;
            if (own.light != kNoLight) own_light = light_at(r, own.light, t);
            const u32 key = pcg3d(pixel, f.first_sample + chain, f.seed).x;
            const float n = float(kSpatialNeighbors);
            Selection s = begin_selection(path_sample(key, 0u).x);
            float own_share = 0.0f, count = own.count;
            const float turn = path_sample(key, 1u).x;
            for (u32 k = 0; k < kSpatialNeighbors; ++k) {
                // Points of a rotated spiral: evenly spread, different in every pixel and frame.
                const float radius = kSpatialRadius * f_sqrt((float(k) + path_sample(key, 2u + k).x) / n) + 1.0f;
                const float angle = 2.0f * kPi * (turn + float(k) * 0.61803399f);
                const int qx = int(g.x) + int(metal::round(radius * f_cos(angle)));
                const int qy = int(g.y) + int(metal::round(radius * f_sin(angle)));
                bool usable = qx >= 0 && qy >= 0 && qx < int(f.width) && qy < int(f.height);
                u32 q = 0;
                if (usable) {
                    q = u32(qy) * f.width + u32(qx);
                    usable = same_surface(p, id, r.positions[q], r.identities[q], id.instance);
                }
                if (!usable) {
                    own_share += 1.0f / n;
                    continue;
                }
                const Reservoir other = r.initial_reservoirs[chain * pixels + q];
                const ShadingPoint y = stored_point(r, r.positions[q], r.identities[q], f.camera.position);
                const float own_there =
                    own.light != kNoLight ? target_at(y, light_at(r, own.light, other.shutter_t), own) : 0.0f;
                own_share += mis_canonical_term(other.count, own_there, own.count, own.target, n);
                float target = 0.0f, weight = 0.0f;
                if (other.light != kNoLight) {
                    target = target_at(x, light_at(r, other.light, t), other);
                    weight = mis_neighbor(other.count, other.target, own.count, target, n) * target * other.weight;
                }
                s = select(s, weight);
                if (s.taken) {
                    kept = other;
                    kept.target = target;
                }
                count += other.count;
            }
            s = select(s, own_share * own.target * own.weight);
            if (s.taken) kept = own;
            kept.weight = contribution_weight(s.sum, kept.target);
            kept.count = count;
            kept.shutter_t = t;
        }
        r.reservoirs[chain * pixels + pixel] = kept;
    }
}

// Shading and visibility of two reservoirs: the pixel's own and the one chosen among the neighbours.
// Both are unbiased estimates of the same light, so their mean is one too, and in a penumbra it is
// half as noisy. The outcome is not written back: a light hidden from here may well light the pixels
// that reuse the reservoir, and the weights that divide the work between pixels ignore shadows, so a
// weight set to zero here would be missing there.
kernel void fast_direct(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        metal::uint3 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x, at = g.z * f.width * f.height + pixel;
    PathSlot slot = empty_slot(pixel, f.first_sample + g.z);
    slot.shutter_t = path_time(f, r, g.xy, pixel, slot.sample);
    const SurfacePosition p = r.positions[pixel];
    u32 rays = 0, mismatches = 0;
    if (p.depth > 0.0f && f.light_count > 0u && f.max_bounces > 0u) {
        const Reservoir reused = r.reservoirs[at], own = r.initial_reservoirs[at];
        const ShadingPoint x = stored_point(r, p, r.identities[pixel], f.camera.position);
        const bool same = own.light == reused.light && own.b1 == reused.b1 && own.b2 == reused.b2;
        for (u32 i = 0; i < (same ? 1u : 2u); ++i) {
            Reservoir s = reused;
            if (i == 1u) s = own;
            if (s.light == kNoLight) continue;
            const LightTriangle l = light_at(r, s.light, s.shutter_t);
            const LightContribution c = light_contribution(x, l, s.b1, s.b2, kLightShare);
            if (!(c.target > 0.0f)) continue;
            ++rays;
            mismatches += slot.shutter_t != s.shutter_t ? 1u : 0u;
            if (!visible(tlas, x.origin, c.direction, c.distance, s.shutter_t)) continue;
            // Two reservoirs that hold the same sample still weigh it differently.
            const float weight = 0.5f * (same ? reused.weight + own.weight : s.weight);
            const Vec3 shine = c.specular * l.emission * weight;
            slot.diffuse = slot.diffuse + l.emission * (c.diffuse * weight);
            slot.specular = slot.specular + shine;
            slot.specular_nearness += luminance(shine) * nearness(p.depth, c.distance);
        }
    }
    r.slots[pixel * f.spp + g.z] = slot;
    rays = metal::simd_sum(rays);
    if (metal::simd_is_first()) atomic_fetch_add_explicit(&counters[kShadowRays], rays, memory_order_relaxed);
    if (mismatches > 0u) atomic_fetch_add_explicit(&counters[kTimeMismatchCount], mismatches, memory_order_relaxed);
}

// --- Extra samples where the regular ones are not enough ----------------------------------------------

// Reserves the path slots of one round.
kernel void fast_top_up(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        threadgroup atomic_uint& group_total [[threadgroup(0)]],
                        threadgroup u32& group_base [[threadgroup(1)]],
                        u32 lane [[thread_index_in_threadgroup]],
                        metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    float wanted = r.tracks[pixel].wanted;
    u32 capacity = f.width * f.height * pass.at_most;
    if ((f.flags & kFastHistory) != 0u) {
        // One round has to do. If the pixels ask for more than fits, all of them get a smaller share.
        capacity = f.extra_capacity;
        const float total = float(atomic_load_explicit(&counters[kWantedSamples], memory_order_relaxed));
        wanted *= f_min(0.95f * float(capacity) / f_max(total, 1.0f), 1.0f);
        // Fractions of a sample are dithered, or a small demand would never be met.
        wanted += screen_sample(f, g, f.frame, kDimReuse).x;
    }
    const u32 count = u32(metal::clamp(int(wanted) - int(pass.earlier), 0, int(pass.at_most)));
    const u32 first = append({&group_total, &group_base, lane}, &counters[kExtraCount], count);
    SlotRange range;
    range.first = pass.first_slot + first;
    range.count = first < capacity ? metal::min(count, capacity - first) : 0u;
    r.extra_ranges[pixel] = range;
    for (u32 k = 0; k < range.count; ++k) {
        r.slots[range.first + k].pixel = pixel;
        r.slots[range.first + k].sample = f.first_extra + pass.earlier + k;
    }
}

kernel void fast_prepare_extra(constant FastParams& f [[buffer(kFastBufParams)]],
                               constant FastPass& pass [[buffer(kFastBufPass)]],
                               device FastCounters& c [[buffer(kFastBufCounters)]]) {
    if ((f.flags & kFastHistory) != 0u) c.extra_count = metal::min(c.extra_count, f.extra_capacity);
    c.extra_samples += c.extra_count;
    c.extra_groups[0] = (c.extra_count + kGroupSize - 1u) / kGroupSize;
    c.extra_groups[1] = c.extra_groups[2] = 1u;
}

// --- Paths ------------------------------------------------------------------------------------------

// Direct light of a sample that has no reservoir, and its first scattered ray.
static PathSlot start_path(constant FastParams& f, constant FastBindings& r, Tlas tlas, PathSlot slot, bool with_direct,
                           thread PathRay& ray, thread bool& alive, thread u32& shadow_rays) {
    alive = false;
    const metal::uint2 g(slot.pixel % f.width, slot.pixel / f.width);
    const SurfacePosition p = r.positions[slot.pixel];
    if (p.depth <= 0.0f) return slot;
    const SurfaceIdentity id = r.identities[slot.pixel];
    const ShadingPoint x = stored_point(r, p, id, f.camera.position);
    if (!scatters(x.material)) return slot;
    const float t = path_time(f, r, g, slot.pixel, slot.sample);
    slot.shutter_t = t;

    if (with_direct && f.light_count > 0u && f.max_bounces > 0u) {
        const LightChoice c = choose_light(f, r, x, kBounceCandidates, screen_sample(f, g, slot.sample, kDimLightPick),
                                           screen_sample(f, g, slot.sample, kDimLightPoint), t);
        if (c.light != kNoLight) {
            ++shadow_rays;
            if (visible(tlas, x.origin, c.value.direction, c.value.distance, t)) {
                slot.diffuse = c.emission * (c.value.diffuse * c.weight);
                slot.specular = c.value.specular * c.emission * c.weight;
                slot.specular_nearness = luminance(slot.specular) * nearness(p.depth, c.value.distance);
            }
        }
    }

    const Sample2 lobe = screen_sample(f, g, slot.sample, kDimLobe);
    const BrdfSample s = sample_brdf(x.material, x.brdf.wo, lobe.x, screen_sample(f, g, slot.sample, kDimScatter));
    if (s.pdf <= 0.0f || f.max_bounces == 0u) return slot;
    const Vec3 direction = to_world(x.basis, s.wi);
    if (dot(x.normal, direction) <= 0.0f) return slot;
    const BrdfTerms terms = eval_brdf_terms(x.material, x.brdf, s.wi);
    // Russian roulette from the start: every surviving path is worth about the same.
    const float survival = f_clamp(max_component(s.weight), 0.05f, 1.0f);
    if (lobe.y >= survival) return slot;
    const float scale = s.wi.z / (s.pdf * survival);
    slot.diffuse_weight = terms.diffuse * scale;
    slot.specular_weight = terms.specular * scale;
    ray.origin = x.origin;
    ray.direction = direction;
    ray.brdf_pdf = s.pdf;
    ray.throughput = vec3(1.0f);
    ray.key = pcg3d(slot.pixel, slot.sample, f.seed).y;
    alive = true;
    return slot;
}

// First scattered ray of the regular samples: one thread per pixel and sample.
kernel void fast_scatter(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         Tlas tlas [[buffer(kFastBufTlas)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         threadgroup atomic_uint& group_total [[threadgroup(0)]],
                         threadgroup u32& group_base [[threadgroup(1)]],
                         u32 lane [[thread_index_in_threadgroup]],
                         metal::uint3 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x, index = pixel * f.spp + g.z;
    PathSlot slot = empty_slot(pixel, f.first_sample + g.z);
    if (g.z < 2u) slot = r.slots[index];  // holds the direct light already
    PathRay ray;
    bool alive;
    u32 shadow_rays = 0;
    slot = start_path(f, r, tlas, slot, g.z >= 2u, ray, alive, shadow_rays);
    ray.slot = index;
    r.slots[index] = slot;
    const u32 at = append({&group_total, &group_base, lane}, &counters[kRayCount], alive ? 1u : 0u);
    if (alive) r.rays[0][at] = ray;
    shadow_rays = metal::simd_sum(shadow_rays);
    if (metal::simd_is_first() && shadow_rays > 0u)
        atomic_fetch_add_explicit(&counters[kShadowRays], shadow_rays, memory_order_relaxed);
}

// The same for the extra samples, which take their direct light from their own candidates.
kernel void fast_scatter_extra(constant FastParams& f [[buffer(kFastBufParams)]],
                               constant FastBindings& r [[buffer(kFastBufBindings)]],
                               constant FastPass& pass [[buffer(kFastBufPass)]],
                               Tlas tlas [[buffer(kFastBufTlas)]],
                               device atomic_uint* counters [[buffer(kFastBufCounters)]],
                               threadgroup atomic_uint& group_total [[threadgroup(0)]],
                               threadgroup u32& group_base [[threadgroup(1)]],
                               u32 lane [[thread_index_in_threadgroup]],
                               u32 i [[thread_position_in_grid]]) {
    PathRay ray;
    bool alive = false;
    u32 shadow_rays = 0;
    if (i < atomic_load_explicit(&counters[kExtraCount], memory_order_relaxed)) {
        const u32 index = pass.first_slot + i;
        PathSlot slot = empty_slot(r.slots[index].pixel, r.slots[index].sample);
        slot = start_path(f, r, tlas, slot, true, ray, alive, shadow_rays);
        ray.slot = index;
        r.slots[index] = slot;
    }
    const u32 at = append({&group_total, &group_base, lane}, &counters[kRayCount], alive ? 1u : 0u);
    if (alive) r.rays[0][at] = ray;
    shadow_rays = metal::simd_sum(shadow_rays);
    if (metal::simd_is_first() && shadow_rays > 0u)
        atomic_fetch_add_explicit(&counters[kShadowRays], shadow_rays, memory_order_relaxed);
}

kernel void fast_prepare_paths(device FastCounters& c [[buffer(kFastBufCounters)]]) {
    c.ray_count[0] = c.shadow_count = c.extra_count = 0u;
}
// Turns queue lengths into indirect dispatches and clears the queues about to be filled. The light
// samples of one bounce are traced side by side with the scattered rays that lead to the next.
kernel void fast_prepare_bounce(constant FastPass& pass [[buffer(kFastBufPass)]],
                                device FastCounters& c [[buffer(kFastBufCounters)]]) {
    const u32 rays = c.ray_count[pass.in_queue], shadows = c.shadow_count;
    c.ray_groups[0] = (rays + kGroupSize - 1u) / kGroupSize;
    c.shadow_groups[0] = (shadows + kGroupSize - 1u) / kGroupSize;
    c.ray_groups[1] = c.ray_groups[2] = c.shadow_groups[1] = c.shadow_groups[2] = 1u;
    c.shadow_pending = shadows;
    c.ray_count[pass.in_queue ^ 1u] = 0u;
    c.shadow_count = 0u;
    c.path_rays += rays;
    c.shadow_rays += shadows;
}

kernel void fast_trace(constant FastBindings& r [[buffer(kFastBufBindings)]],
                       constant FastPass& pass [[buffer(kFastBufPass)]],
                       Tlas tlas [[buffer(kFastBufTlas)]],
                       device const FastCounters& c [[buffer(kFastBufCounters)]],
                       u32 i [[thread_position_in_grid]]) {
    if (i >= c.ray_count[pass.in_queue]) return;
    device const PathRay& ray = r.rays[pass.in_queue][i];
#if SORA_MOTION
    const float t = r.slots[ray.slot].shutter_t;
#else
    const float t = 0.0f;
#endif
    const RayHit hit = trace_closest(tlas, ray.origin, ray.direction, t);
    device PathHit& out = r.hits[i];
    out.distance = hit.distance;
    out.instance = hit.instance;
    out.primitive = hit.primitive;
    out.b1 = hit.b1;
    out.b2 = hit.b2;
}

// One scattering event: collect emission, choose one light sample, continue.
kernel void fast_bounce(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        threadgroup atomic_uint* group_totals [[threadgroup(0)]],
                        threadgroup u32* group_bases [[threadgroup(1)]],
                        u32 lane [[thread_index_in_threadgroup]],
                        u32 i [[thread_position_in_grid]]) {
    PathRay next;
    ShadowRay shadow;
    bool alive = false, lit = false;
    if (i < atomic_load_explicit(&counters[pass.in_queue], memory_order_relaxed)) {
        const PathRay ray = r.rays[pass.in_queue][i];
        const PathHit found = r.hits[i];
        RayHit hit;
        hit.distance = found.distance;
        hit.instance = found.instance;
        hit.primitive = found.primitive;
        hit.b1 = found.b1;
        hit.b2 = found.b2;
        const u32 pixel = r.slots[ray.slot].pixel;
        const float t = r.slots[ray.slot].shutter_t;
        float first_nearness = 0.0f;
        Vec3 light = vec3(0.0f);
        if (hit.instance == kNoHit) {
            light = ray.throughput * f.environment;
        } else {
            const Vec3 wo = -ray.direction;
            const Surface s = surface_at(r, hit, wo, t);
            const Material m = r.materials[s.material];
            if (pass.depth == 1u) first_nearness = nearness(r.positions[pixel].depth, hit.distance);
            if (s.cos_front > 0.0f && s.first_light != kNoLight) {
                light = ray.throughput * m.emission *
                        light_share_of_brdf(ray.brdf_pdf, light_pdf_of_hit(r, s, hit), kLightShare);
            }
            if (pass.depth < f.max_bounces && scatters(m)) {
                const ShadingPoint x = shading_point(s.position, s.ng, s.ns, wo, m);
                const u32 dim = pass.depth * 4u;
                const LightChoice c = choose_light(f, r, x, kBounceCandidates, path_sample(ray.key, dim),
                                                   path_sample(ray.key, dim + 1u), t);
                if (c.light != kNoLight) {
                    lit = true;
                    shadow.origin = x.origin;
                    shadow.slot = ray.slot;
                    shadow.direction = c.value.direction;
                    shadow.distance = c.value.distance;
                    shadow.radiance =
                        ray.throughput * (m.base_color * c.value.diffuse + c.value.specular) * c.emission * c.weight;
                    shadow.shutter_t = t;
                }
                const Sample2 lobe = path_sample(ray.key, dim + 2u);
                const BrdfSample b = sample_brdf(m, x.brdf.wo, lobe.x, path_sample(ray.key, dim + 3u));
                const Vec3 direction = to_world(x.basis, b.wi);
                if (b.pdf > 0.0f && dot(s.ng, direction) > 0.0f) {
                    next.throughput = ray.throughput * b.weight;
                    const float survival = f_clamp(max_component(next.throughput), 0.05f, 1.0f);
                    if (!is_black(next.throughput) && lobe.y < survival) {
                        next.throughput = next.throughput / survival;
                        next.origin = x.origin;
                        next.direction = direction;
                        next.brdf_pdf = b.pdf;
                        next.slot = ray.slot;
                        next.key = ray.key;
                        alive = true;
                    }
                }
            }
        }
        device PathSlot& slot = r.slots[ray.slot];
        if (pass.depth == 1u) slot.first_nearness = first_nearness;
        slot.arrived = slot.arrived + light;
    }
    const u32 at = append({&group_totals[0], &group_bases[0], lane}, &counters[pass.in_queue ^ 1u], alive ? 1u : 0u);
    if (alive) r.rays[pass.in_queue ^ 1u][at] = next;
    const u32 shadow_at = append({&group_totals[1], &group_bases[1], lane}, &counters[kShadowCount], lit ? 1u : 0u);
    if (lit) r.shadow_rays[shadow_at] = shadow;
}

// A path has at most one shadow ray per scattering event, so no two threads write the same slot.
kernel void fast_shadow(constant FastBindings& r [[buffer(kFastBufBindings)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        u32 i [[thread_position_in_grid]]) {
    if (i >= atomic_load_explicit(&counters[kShadowPending], memory_order_relaxed)) return;
    device const ShadowRay& s = r.shadow_rays[i];
    device PathSlot& slot = r.slots[s.slot];
    if (s.shutter_t != slot.shutter_t)
        atomic_fetch_add_explicit(&counters[kTimeMismatchCount], 1u, memory_order_relaxed);
    if (!visible(tlas, s.origin, s.direction, s.distance, s.shutter_t)) return;
    slot.arrived = slot.arrived + s.radiance;
}

// --- Per-pixel sums -----------------------------------------------------------------------------------

static bool finite(Vec3 v) {
    return ((float_bits(v.x) & 0x7f800000u) != 0x7f800000u) && ((float_bits(v.y) & 0x7f800000u) != 0x7f800000u) &&
           ((float_bits(v.z) & 0x7f800000u) != 0x7f800000u);
}
static bool any_nan(Vec3 v) { return is_nan_bits(v.x) || is_nan_bits(v.y) || is_nan_bits(v.z); }

// Adds the finished paths of a round to the sums of their pixel's two chains. Round 0 starts them and
// holds the regular samples next to the first extra ones.
kernel void fast_collect(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         constant FastPass& pass [[buffer(kFastBufPass)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    Accumulated sum;
    SlotRange range;
    range.first = range.count = 0u;
    if (pass.at_most > 0u) range = r.extra_ranges[pixel];
    const u32 regular = pass.round == 0u ? f.spp : 0u;
    if (pass.round == 0u) {
        sum.diffuse.a = sum.diffuse.b = sum.specular.a = sum.specular.b = vec3(0.0f);
        sum.diffuse.count_a = sum.diffuse.count_b = sum.specular.count_a = sum.specular.count_b = 0.0f;
        sum.nearness = sum.nearness_weight = sum.pad0 = sum.pad1 = 0.0f;
    } else {
        if (range.count == 0u) return;
        sum = r.sums[pixel];
    }
    const u32 count = r.positions[pixel].depth > 0.0f ? regular + range.count : 0u;
    u32 nans = 0, infs = 0;
    for (u32 k = 0; k < count; ++k) {
        PathSlot s = r.slots[k < regular ? pixel * f.spp + k : range.first + (k - regular)];
        s.diffuse = s.diffuse + s.arrived * s.diffuse_weight;
        s.specular_nearness += luminance(s.arrived * s.specular_weight) * s.first_nearness;
        s.specular = s.specular + s.arrived * s.specular_weight;
        if (!finite(s.diffuse) || !finite(s.specular)) {
            if (any_nan(s.diffuse) || any_nan(s.specular)) ++nans;
            else ++infs;
            continue;
        }
        if ((s.sample & 1u) == 0u) {
            sum.diffuse.a = sum.diffuse.a + s.diffuse;
            sum.specular.a = sum.specular.a + s.specular;
            sum.diffuse.count_a += 1.0f;
        } else {
            sum.diffuse.b = sum.diffuse.b + s.diffuse;
            sum.specular.b = sum.specular.b + s.specular;
            sum.diffuse.count_b += 1.0f;
        }
        sum.nearness += s.specular_nearness;
        sum.nearness_weight += luminance(s.specular);
    }
    sum.specular.count_a = sum.diffuse.count_a;
    sum.specular.count_b = sum.diffuse.count_b;
    r.sums[pixel] = sum;
    if (nans > 0u) atomic_fetch_add_explicit(&counters[kNanCount], nans, memory_order_relaxed);
    if (infs > 0u) atomic_fetch_add_explicit(&counters[kInfCount], infs, memory_order_relaxed);
}
