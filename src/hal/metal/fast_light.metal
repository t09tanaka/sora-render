// Fast pipeline, first half: G-buffer, direct light with reservoir reuse, and indirect light by path
// tracing. All filtering happens in fast_filter.metal. The estimates here are unbiased, with one exception
// while the filter is on: a path may end on what the previous frame shows, see cached_light().

// --- G-buffer -------------------------------------------------------------------------------------

kernel void fast_gbuffer(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         Tlas tlas [[buffer(kFastBufTlas)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    const float width = float(f.width), height = float(f.height);
    const Vec3 direction = camera_direction(f.camera, float(g.x) + 0.5f, float(g.y) + 0.5f, width, height);
    const float t = frame_sample(f, g, kDimSurfaceTime).x;
    Sight sight;
    if (kLooks) {
        NoBranches none;
        sight = look_along(f, r, tlas, direction, t, true, hole_key(pixel, kCentreRay, 0u), none);
    }
    const RayHit hit = kLooks ? sight.hit : trace_closest(tlas, f.camera.position, direction, t);

    SurfacePoint surface;
    surface.depth = 0.0f;
    surface.shading_normal = surface.geometric_normal = 0u;
    surface.instance = kNoHit;
    Track track;
    track.x = float(g.x) + 0.5f;
    track.y = float(g.y) + 0.5f;
    track.shutter_t = kAnyTime;
    float wanted = float(f.spp);
    u32 taps = 0u;

    if (hit.instance != kNoHit) {
        const Surface s = kLooks ? sight.surface : surface_at(r, hit, -direction, t);
        const bool bent = kGlass && sight.events > 0u;  // on its way through glass
        const u32 side = (s.cos_front > 0.0f ? kSeenFromFront : 0u) | (bent ? kThroughGlass : 0u);
        // Behind glass it is as far away as light has to travel, so that it is in front of the camera in any case.
        surface.depth = bent ? sight.distance * dot(direction, f.camera.forward)
                             : dot(s.position - f.camera.position, f.camera.forward);
        surface.shading_normal = pack_normal(s.ns);
        surface.geometric_normal = pack_normal(s.ng);
        surface.instance = hit.instance | side;
        if (moves(r.instances[hit.instance])) track.shutter_t = t;

        const PreviousTransform before = r.previous_transforms[hit.instance];
        if ((f.flags & kFastHistory) != 0u && before.instance != kNoHit) {
            const Vec3 old = transform_point(lerp(before.open, before.close, t), s.object_position);
            FilmPoint film = camera_project(f.previous_camera, old, width, height);
            if (bent) {
                // Glass shifts what is behind it. It did so by about as much in the previous frame. A reflection of
                // something behind the camera moves with the glass, for want of anything better.
                const FilmPoint straight = camera_project(f.camera, s.position, width, height);
                const PreviousTransform pane = r.previous_transforms[sight.first_instance];
                if (film.depth > 0.0f && straight.depth > 0.0f) {
                    film.x += float(g.x) + 0.5f - straight.x;
                    film.y += float(g.y) + 0.5f - straight.y;
                } else if (pane.instance != kNoHit) {
                    film = camera_project(f.previous_camera,
                                          transform_point(lerp(pane.open, pane.close, t), sight.first_object_position),
                                          width, height);
                }
                if (film.depth > 0.0f) {
                    track.x = film.x;
                    track.y = film.y;
                    taps = kHasPrevious | matching_points(f, r, film.x, film.y, old, surface.depth, surface,
                                                          before.instance | side);
                }
            } else if (film.depth > 0.0f) {
                track.x = film.x;
                track.y = film.y;
                taps = kHasPrevious |
                       matching_taps(f, r, film.x, film.y, old, film.depth, surface, before.instance | side);
            }
        }
        if ((f.flags & kFastDenoise) != 0u) {
            const bool known = (taps & kAllTaps) != 0u;
            wanted = known ? float(metal::abs(r.previous_needed[nearest_tap(f, track.x, track.y, taps & kAllTaps)]))
                           : float(f.fresh_samples);
            if (kLooks ? !scatters(sight.material) || is_black(sight.weight) : !scatters(r.materials[s.material]))
                wanted = 0.0f;
        }
    }
    if (kLooks) {
        PixelLook look;
        look.base_color = to_half(hit.instance == kNoHit ? vec3(0.0f) : sight.material.base_color, 1.0f);
#if SORA_LAYERS  // both roughnesses, which a normal map may have changed
        look.roughness = as_type<half>(metal::ushort(metal::pack_float_to_unorm4x8(
            hit.instance == kNoHit ? metal::float4(1.0f, 1.0f, 0.0f, 0.0f)
                                   : metal::float4(sight.material.roughness, sight.material.clearcoat_roughness, 0.0f, 0.0f))));
#else
        look.roughness = hit.instance == kNoHit ? 1.0h : half(sight.material.roughness);
#endif
        look.weight = to_half(sight.weight, 1.0f);
        look.glass = u16(kGlass ? sight.glass & 0xffffu : 0u);
        look.shown = to_half(sight.shown, f.signal_scale);
        look.events_metallic = u16(sight.events);
        if (kTextures && hit.instance != kNoHit)
            look.events_metallic |= u16(u32(f_clamp(sight.material.metallic, 0.0f, 1.0f) * 255.0f + 0.5f) << 8);
        r.looks[pixel] = look;
    }
    if (kGlass) {
        SeenPoint point;
        point.position = hit.instance == kNoHit ? vec3(0.0f) : sight.surface.position;
        point.to_eye = pack_normal(-sight.direction);
        point.medium = sight.medium;
        r.points[pixel] = point;
        const u32 more = metal::simd_sum(sight.events);
        if (metal::simd_is_first() && more > 0u)
            atomic_fetch_add_explicit(&counters[kPathRays], more, memory_order_relaxed);
    }
    track.wanted = half(wanted);
    track.taps = u16(taps);
    r.surfaces[pixel] = surface;
    r.tracks[pixel] = track;
    r.marks[pixel] = r.edges[pixel] = 0u;
    r.linear[pixel] = vec3(0.0f);
    const u32 extra = u32(metal::simd_sum(f_max(wanted - float(f.spp), 0.0f)));
    if (metal::simd_is_first() && extra > 0u)
        atomic_fetch_add_explicit(&counters[kWantedSamples], extra, memory_order_relaxed);
}

// --- Direct light ---------------------------------------------------------------------------------

// The path in a slot during the round of `pass`: round 0 has the regular samples of all pixels in front.
static PathName path_name(constant FastParams& f, constant FastBindings& r, constant FastPass& pass, u32 slot) {
    if (pass.round > 0u || slot >= f.width * f.height * f.spp) return r.names[slot];
    PathName p;
    p.pixel = slot / f.spp;
    p.sample = pack_sample(regular_sample(f, metal::uint2(p.pixel % f.width, p.pixel / f.width), slot % f.spp));
    return p;
}
// Every ray of a path sees the world at this time.
static float time_of(constant FastParams& f, constant FastBindings& r, PathName p) {
    return path_time(f, r, metal::uint2(p.pixel % f.width, p.pixel / f.width), unpack_sample(p.sample));
}
static u32 path_key(constant FastParams& f, PathName p) { return pcg3d(p.pixel, p.sample, f.seed).y; }

static PathSlot empty_slot() {
    PathSlot s;
    s.diffuse = s.specular = s.specular_weight = s.arrived = metal::half3(0.0h);
    s.diffuse_weight = s.nearness = 0.0h;
    return s;
}

static float target_at(FastTarget x, LightTriangle l, Reservoir s) {
    return light_target(x, l, s.b1, s.b2, kLightShare);
}

// A reservoir of `chain` in the previous frame that this surface may go on with, kNoHit if there is none.
// With one sample per frame each pixel has a reservoir of one chain only, and the chains alternate like
// the colours of a checkerboard. The reservoir is not that of the same surface point but of one in a ring
// around it, so reuse across frames spreads samples over the surface as well: neighbours that all kept
// their own would share their noise over time, and noise that pixels inside the core of the wavelet filter
// have in common would survive it.
static u32 previous_reservoir(constant FastParams& f, constant FastBindings& r, Track track, u32 chain, Sample2 u) {
    const u32 taps = u32(track.taps) & kAllTaps, pixels = f.width * f.height;
    if ((f.flags & kFastTemporalReuse) == 0u || taps == 0u) return kNoHit;
    const Footprint p = footprint(track.x, track.y);
    float best = -1.0f;
    u32 place = kNoHit, best_layer = 0u;
    metal::int2 at;
    for (u32 k = 0; k < 4u; ++k) {
        if ((taps & (1u << k)) == 0u) continue;
        const metal::int2 q = tap(p, k);
        const u32 layer = (chain + f.previous_first_sample + parity_of(metal::uint2(q))) & 1u;
        const float weight = tap_weight(p, k);
        if (layer >= f.previous_layers || weight <= best) continue;
        best = weight;
        at = q;
        best_layer = layer;
    }
    if (best < 0.0f) return kNoHit;
    place = u32(at.y) * f.width + u32(at.x);
    if ((f.flags & kFastSpatialReuse) == 0u) return best_layer * pixels + place;
    const float radius = f_lerp(kSpatialRadiusMin, kSpatialRadiusMax, u.x), angle = 2.0f * kPi * u.y;
    metal::int2 q = at + metal::int2(metal::round(radius * metal::float2(f_cos(angle), f_sin(angle))));
    q.x ^= int(u32(q.x + q.y + at.x + at.y) & 1u);  // the same colour of the checkerboard
    if (q.x >= 0 && q.y >= 0 && q.x < int(f.width) && q.y < int(f.height)) {
        const u32 other = u32(q.y) * f.width + u32(q.x);
        const SurfacePoint here = r.previous_surfaces[place], there = r.previous_surfaces[other];
        if (same_surface(seen_position(f.previous_camera, f, r.previous_points, at, here), here, here.depth,
                         seen_position(f.previous_camera, f, r.previous_points, q, there), there, here.instance))
            place = other;
    }
    return best_layer * pixels + place;
}

// Fresh candidates, merged with what the same surface point kept from the previous frame.
kernel void fast_reservoirs(constant FastParams& f [[buffer(kFastBufParams)]],
                            constant FastBindings& r [[buffer(kFastBufBindings)]],
                            metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x, pixels = f.width * f.height, layers = metal::min(f.spp, 2u);
    const SurfacePoint surface = r.surfaces[pixel];
    // Nothing has been looked for where nothing is reflected, so the count is zero there: otherwise the next frame
    // would leave a share of its light to samples that do not exist.
    if (surface.depth <= 0.0f || f.light_count == 0u || !scatters(material_of(r, surface, pixel))) {
        for (u32 layer = 0; layer < layers; ++layer)
            r.reservoirs[layer * pixels + pixel] = pack_reservoir(empty_reservoir());
        return;
    }
    const Track track = r.tracks[pixel];
    const Material material = material_of(r, surface, pixel);
    const FastPoint x = stored_point(f.camera, f, r.points, g, surface, material);
    const float candidates = float(kLightCandidates);
    for (u32 layer = 0; layer < layers; ++layer) {
        const ChainSample sample = regular_sample(f, g, layer);
        const float t = path_time(f, r, g, sample);
        const LightPick fresh = choose_light(f, r, x, kLightCandidates, kLightShare,
                                               screen_sample(f, g, sample, kDimLightPick),
                                               screen_sample(f, g, sample, kDimLightPoint), t);
        Reservoir kept;
        kept.light = fresh.light;
        kept.b1 = fresh.b1;
        kept.b2 = fresh.b2;
        kept.weight = fresh.weight;
        kept.target = fresh.target;
        kept.count = candidates;
        const u32 key = pcg3d(pixel, pack_sample(sample), f.seed).z;
        const u32 place = previous_reservoir(f, r, track, sample.chain, path_sample(key, 1u));
        Reservoir before = empty_reservoir();
        if (place != kNoHit) before = unpack_reservoir(r.previous_reservoirs[place]);
        const float count = f_min(before.count, kReservoirCap);
        if (count > 0.0f) {
            const u32 q = place % pixels;
            const FastTarget old = target_point(stored_point(
                f.previous_camera, f, r.previous_points, metal::uint2(q % f.width, q / f.width), r.previous_surfaces[q],
                material));
            const FastTarget here = target_point(x);
            Selection s = begin_selection(path_sample(key, 0u).x);
            float mine = 0.0f, theirs = 0.0f;
            if (fresh.light != kNoLight) {
                const LightTriangle l = light_at(r, fresh.light, t, kept.b1, kept.b2);
                const float there =
                    target_at(old, shaped(r, l, fresh.light, kept.b1, kept.b2, old.origin, t), kept);
                mine = mis_balance(candidates * kept.target, count * there) * kept.target * kept.weight;
            }
            float target = 0.0f;
            if (before.light != kNoLight) {
                // Both weights have to judge a sample by the same light, or they would not add up to
                // one after it has moved or dimmed. So the stored target is of no use here.
                const LightTriangle l = light_at(r, before.light, t, before.b1, before.b2);
                target = target_at(here, shaped(r, l, before.light, before.b1, before.b2, here.origin, t), before);
                const float there =
                    target_at(old, shaped(r, l, before.light, before.b1, before.b2, old.origin, t), before);
                theirs = mis_balance(count * there, candidates * target) * target * before.weight;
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
        r.reservoirs[layer * pixels + pixel] = pack_reservoir(kept);
    }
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
    float wanted = f_max(float(r.tracks[pixel].wanted) - float(f.spp), 0.0f);
    u32 capacity = f.width * f.height * pass.at_most;
    if ((f.flags & kFastHistory) != 0u) {
        // One round has to do. If the pixels ask for more than fits, all of them get a smaller share.
        capacity = f.extra_capacity;
        const float total = float(atomic_load_explicit(&counters[kWantedSamples], memory_order_relaxed));
        wanted *= f_min(0.95f * float(capacity) / f_max(total, 1.0f), 1.0f);
        // Fractions of a sample are dithered, or a small demand would never be met.
        wanted += frame_sample(f, g, kDimDither).x;
    }
    const u32 count = u32(metal::clamp(int(wanted) - int(pass.earlier), 0, int(pass.at_most)));
    const u32 first = append({&group_total, &group_base, lane}, &counters[kExtraCount], count);
    SlotRange range;
    range.first = pass.first_slot + first;
    range.count = first < capacity ? metal::min(count, capacity - first) : 0u;
    r.extra_ranges[pixel] = range;
    for (u32 k = 0; k < range.count; ++k) {
        r.names[range.first + k].pixel = pixel;
        r.names[range.first + k].sample =
            pack_sample(extra_sample(f.frame, f.first_sample + f.spp, pass.earlier + k, parity_of(g)));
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

static PathRay scattered_ray(Vec3 origin, u32 slot, Vec3 direction, float pdf, Vec3 throughput, u32 medium) {
    PathRay ray;
    ray.origin = origin;
    ray.slot = slot;
    ray.direction = pack_normal(direction);
    ray.brdf_pdf = pdf;
    ray.throughput = to_half(throughput, 1.0f);
    ray.medium = u16(medium);
    return ray;
}

// Starts a path: direct light, taken from `reservoir` if there is one and from new candidates otherwise, and
// the first scattered ray. One that goes to the diffuse lobe is only taken with a probability of `survival`.
static PathSlot start_path(constant FastParams& f, constant FastBindings& r, u32 pixel, u32 packed,
                           u32 index, u32 reservoir, float survival, thread PathRay& ray, thread bool& alive,
                           thread DirectRay& direct, thread bool& lit) {
    PathSlot slot = empty_slot();
    alive = lit = false;
    const metal::uint2 g(pixel % f.width, pixel / f.width);
    const SurfacePoint surface = r.surfaces[pixel];
    if (surface.depth <= 0.0f || f.max_bounces == 0u) return slot;
    const Material material = material_of(r, surface, pixel);
    if (!scatters(material)) return slot;
    if (kGlass && (u32(r.looks[pixel].events_metallic) & 0xffu) >= f.max_bounces) return slot;
    const FastPoint x = stored_point(f.camera, f, r.points, g, surface, material);
    const u32 medium = through_glass(surface) ? r.points[pixel].medium : 0u;
    const ChainSample sample = unpack_sample(packed);
    const float t = path_time(f, r, g, sample);

    LightPick c;
    c.light = kNoLight;
    if (f.light_count > 0u && reservoir != kNoHit) {
        const Reservoir s = unpack_reservoir(r.reservoirs[reservoir]);
        c = {s.light, s.b1, s.b2, s.target, s.weight};
    } else if (f.light_count > 0u) {
        c = choose_light(f, r, x, kExtraCandidates, kLightShare, screen_sample(f, g, sample, kDimLightPick),
                         screen_sample(f, g, sample, kDimLightPoint), t);
    }
    // The outcome of the shadow ray is not written back to the reservoir: a light hidden from here may well
    // light the pixels that go on with it, and the weights that divide the work between pixels ignore
    // shadows, so a weight set to zero here would be missing there.
    if (c.light != kNoLight) {
        LightTriangle l = shaped(r, light_at(r, c.light, t, c.b1, c.b2), c.light, c.b1, c.b2, x.origin, t);
        const LightContribution value = light_contribution(x, l, c.b1, c.b2, kLightShare);
        if (value.target > 0.0f) {
            if (kAirMatters)
                l.emission = l.emission * transmitted(f, r, medium, x.origin, value.direction, value.distance);
            slot.diffuse = to_half(l.emission * (value.diffuse * c.weight), f.signal_scale);
            slot.specular = to_half(value.specular * l.emission * c.weight, f.signal_scale);
            direct = {x.origin, index, value.direction * value.distance};
            lit = true;
        }
    }

    // The weights against light samples do not have to know of the thinning, as long as both sides use the same.
    const Sample2 lobe = screen_sample(f, g, sample, kDimLobe);
    if ((lobe.x >= x.brdf.p_spec && lobe.y >= survival) || x.brdf.wo.z <= 0.0f) return slot;
    const Vec3 wi = sample_direction(x.brdf, lobe.x, screen_sample(f, g, sample, kDimScatter));
    const Vec3 direction = to_world(x.basis, wi);
    if (!(wi.z > 0.0f && dot(x.normal, direction) > 0.0f)) return slot;
    const BrdfTerms terms = eval_brdf_terms(x.material, x.brdf, wi);
    if (!(terms.pdf > 0.0f)) return slot;
    const float scale = wi.z / thinned_pdf(x.brdf, terms.pdf, wi.z, survival);
    slot.diffuse_weight = to_half(terms.diffuse * scale);
    slot.specular_weight = to_half(terms.specular, scale);
    ray = scattered_ray(x.origin, index, direction, terms.pdf, vec3(1.0f), medium);
    alive = true;
    return slot;
}

// Rays of a threadgroup that have about the same direction become neighbours in the queue. The lanes of a SIMD group
// then take similar ways through the scene, and wait less for each other.
struct SortedGroup {
    threadgroup atomic_uint* sizes;  // of the bins, kDirectionBins of them
    threadgroup u32* base;
    u32 lane;  // index of the thread in its threadgroup
};
static u32 direction_bin(u32 direction) {  // octahedral, as from pack_normal()
    const u32 biased = direction ^ 0x80008000u;
    return (biased >> 14 & 3u) | (biased >> 28 & 12u);
}
// Like append(). Every thread of the group must call this.
static u32 append_sorted(SortedGroup a, device atomic_uint* queue, bool wanted, u32 bin) {
    // Not one bin per thread: at the borders of the image a group may have fewer threads than there are bins.
    for (u32 k = 0; k < kDirectionBins && a.lane == 0u; ++k)
        atomic_store_explicit(&a.sizes[k], 0u, memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    u32 at = wanted ? atomic_fetch_add_explicit(&a.sizes[bin], 1u, memory_order_relaxed) : 0u;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    u32 total = 0u;
    for (u32 k = 0; k < kDirectionBins; ++k) {
        if (k == bin) at += total;
        total += atomic_load_explicit(&a.sizes[k], memory_order_relaxed);
    }
    if (a.lane == 0u) *a.base = total > 0u ? atomic_fetch_add_explicit(queue, total, memory_order_relaxed) : 0u;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return *a.base + at;
}

// --- The sun at the first hits ------------------------------------------------------------------------

// The light sample of the sun for the path in slot `index`, which takes one at every first hit, next to that of the
// lamps. It runs after fast_direct(), which puts out the light in a slot whose lamp is hidden.
static u32 add_sun(constant FastParams& f, constant FastBindings& r, Tlas tlas, u32 pixel, u32 packed, u32 index) {
    const metal::uint2 g(pixel % f.width, pixel / f.width);
    const SurfacePoint surface = r.surfaces[pixel];
    if (surface.depth <= 0.0f) return 0u;
    const Material material = material_of(r, surface, pixel);
    if (!scatters(material)) return 0u;
    if (kGlass && (u32(r.looks[pixel].events_metallic) & 0xffu) >= f.max_bounces) return 0u;
    const FastPoint x = stored_point(f.camera, f, r.points, g, surface, material);
    const ChainSample sample = unpack_sample(packed);
    const SunLight sun = sun_light(f, x, screen_sample(f, g, sample, kDimSun));
    if (!sun.valid) return 0u;
    const float t = path_time(f, r, g, sample);
    if (!visible(f, r, tlas, x.origin, sun.direction, kSunDistance, t, hole_key(pixel, packed, kSunSegment)))
        return 1u;
    Vec3 passed = vec3(1.0f);
    if (kAirMatters)
        passed = transmitted(f, r, through_glass(surface) ? r.points[pixel].medium : 0u, x.origin, sun.direction, 1e30f);
    device PathSlot& slot = r.slots[index];
    slot.diffuse = to_half(from_half(slot.diffuse, 1.0f) + sun.diffuse * passed * f.signal_scale, 1.0f);
    slot.specular = to_half(from_half(slot.specular, 1.0f) + sun.specular * passed * f.signal_scale, 1.0f);
    return 1u;
}
static void count_shadow_rays(device atomic_uint* counters, u32 rays) {
    rays = metal::simd_sum(rays);
    if (metal::simd_is_first() && rays > 0u)
        atomic_fetch_add_explicit(&counters[kShadowRays], rays, memory_order_relaxed);
}

kernel void fast_sun(constant FastParams& f [[buffer(kFastBufParams)]],
                     constant FastBindings& r [[buffer(kFastBufBindings)]],
                     Tlas tlas [[buffer(kFastBufTlas)]],
                     device atomic_uint* counters [[buffer(kFastBufCounters)]],
                     metal::uint3 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    count_shadow_rays(counters,
                      add_sun(f, r, tlas, pixel, pack_sample(regular_sample(f, g.xy, g.z)), pixel * f.spp + g.z));
}

kernel void fast_sun_extra(constant FastParams& f [[buffer(kFastBufParams)]],
                           constant FastBindings& r [[buffer(kFastBufBindings)]],
                           constant FastPass& pass [[buffer(kFastBufPass)]],
                           Tlas tlas [[buffer(kFastBufTlas)]],
                           device atomic_uint* counters [[buffer(kFastBufCounters)]],
                           u32 i [[thread_position_in_grid]]) {
    u32 rays = 0u;
    if (i < atomic_load_explicit(&counters[kExtraCount], memory_order_relaxed)) {
        const u32 index = pass.first_slot + i;
        rays = add_sun(f, r, tlas, r.names[index].pixel, r.names[index].sample, index);
    }
    count_shadow_rays(counters, rays);
}

// The first rays of a path: the scattered one, and the one that looks whether the light sample is hidden.
static void queue_rays(constant FastBindings& r, device atomic_uint* counters, SortedGroup rays, SortedGroup directs,
                       PathRay ray, bool alive, DirectRay direct, bool lit) {
    const u32 at = append_sorted(rays, &counters[kRayCount], alive, alive ? direction_bin(ray.direction) : 0u);
    if (alive) r.rays[0][at] = ray;
    const u32 direct_at = append_sorted(directs, &counters[kDirectCount], lit,
                                        lit ? direction_bin(pack_normal(direct.to_light)) : 0u);
    if (lit) r.direct_rays[direct_at] = direct;
}

// The regular samples: one thread per pixel and sample. Where the history leaves little to do, only some of
// the scattered rays are traced; the others stand for black, and the traced ones for more.
kernel void fast_scatter(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         threadgroup atomic_uint* group_totals [[threadgroup(0)]],
                         threadgroup u32* group_bases [[threadgroup(1)]],
                         u32 lane [[thread_index_in_threadgroup]],
                         metal::uint3 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x, index = pixel * f.spp + g.z;
    PathRay ray;
    DirectRay direct;
    bool alive, lit;
    const float survival = f_clamp(float(r.tracks[pixel].wanted) / float(f.spp), kLeastSurvival, 1.0f);
    const PathSlot slot = start_path(f, r, pixel, pack_sample(regular_sample(f, g.xy, g.z)), index,
                                     g.z < 2u ? g.z * f.width * f.height + pixel : kNoHit, survival, ray, alive,
                                     direct, lit);
    r.slots[index] = slot;
    queue_rays(r, counters, {group_totals, &group_bases[0], lane}, {group_totals + kDirectionBins, &group_bases[1], lane}, ray,
               alive, direct, lit);
}

// The same for the extra samples, which take their direct light from their own candidates.
kernel void fast_scatter_extra(constant FastParams& f [[buffer(kFastBufParams)]],
                               constant FastBindings& r [[buffer(kFastBufBindings)]],
                               constant FastPass& pass [[buffer(kFastBufPass)]],
                               device atomic_uint* counters [[buffer(kFastBufCounters)]],
                               threadgroup atomic_uint* group_totals [[threadgroup(0)]],
                               threadgroup u32* group_bases [[threadgroup(1)]],
                               u32 lane [[thread_index_in_threadgroup]],
                               u32 i [[thread_position_in_grid]]) {
    PathRay ray;
    DirectRay direct;
    bool alive = false, lit = false;
    if (i < atomic_load_explicit(&counters[kExtraCount], memory_order_relaxed)) {
        const u32 index = pass.first_slot + i;
        r.slots[index] = start_path(f, r, r.names[index].pixel, r.names[index].sample, index, kNoHit, 1.0f, ray,
                                    alive, direct, lit);
    }
    queue_rays(r, counters, {group_totals, &group_bases[0], lane}, {group_totals + kDirectionBins, &group_bases[1], lane}, ray,
               alive, direct, lit);
}

kernel void fast_prepare_paths(device FastCounters& c [[buffer(kFastBufCounters)]]) {
    c.ray_count[0] = c.shadow_count = c.extra_count = c.direct_count = 0u;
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
    c.all_path_rays += RayCount(c.path_rays) + rays;
    c.all_shadow_rays += RayCount(c.shadow_rays) + shadows;
    c.path_rays = c.shadow_rays = 0u;
    if (pass.depth == 1u) {
        c.direct_groups[0] = (c.direct_count + kGroupSize - 1u) / kGroupSize;
        c.direct_groups[1] = c.direct_groups[2] = 1u;
        c.all_shadow_rays += c.direct_count;
    }
}

kernel void fast_trace(constant FastParams& f [[buffer(kFastBufParams)]],
                       constant FastBindings& r [[buffer(kFastBufBindings)]],
                       constant FastPass& pass [[buffer(kFastBufPass)]],
                       Tlas tlas [[buffer(kFastBufTlas)]],
                       device const FastCounters& c [[buffer(kFastBufCounters)]],
                       u32 i [[thread_position_in_grid]]) {
    if (i >= c.ray_count[pass.in_queue]) return;
    device const PathRay& ray = r.rays[pass.in_queue][i];
    const PathName name = path_name(f, r, pass, ray.slot);
    const float t = time_of(f, r, name);
    r.hits[i] = trace_closest(f, r, tlas, ray.origin, unpack_normal(ray.direction), t,
                              hole_key(name.pixel, name.sample, path_segment(pass.depth)));
}

// Diffuse light that the previous frame shows at a surface point, if it shows the point at all, without
// the part of the BRDF that turns with the view. Where the light has not changed lately, that is as good as what
// the image itself is made of, and far less noisy than another path. `mirrored` tells that it ends up in a
// reflection, which is never taken for cached light itself.
static bool cached_light(constant FastParams& f, constant FastBindings& r, Surface s, RayHit hit, bool mirrored,
                         thread Vec3& light) {
    if ((f.flags & kFastKnownLight) == 0u) return false;
    const FilmPoint film = camera_project(f.previous_camera, s.position, float(f.width), float(f.height));
    const float pixel_size = film.depth * 2.0f * length(f.previous_camera.up) / float(f.height);
    if (!mirrored && hit.distance < kCachedReach * pixel_size) return false;
    if (!(film.depth > 0.0f && film.x >= 0.0f && film.y >= 0.0f && film.x < float(f.width) && film.y < float(f.height)))
        return false;
    const metal::int2 q = metal::int2(int(film.x), int(film.y));
    const u32 pixel = u32(q.y) * f.width + u32(q.x);
    if ((f.flags & kFastSettled) == 0u) {
        const HistoryCounts n = r.previous_counts[pixel];
        if (float(n.diffuse_a) + float(n.diffuse_b) < kUndisturbedSamples) return false;
    }
    const SurfacePoint seen = r.previous_surfaces[pixel];
    if (seen.depth <= 0.0f || seen.instance != (hit.instance | (s.cos_front > 0.0f ? kSeenFromFront : 0u)))
        return false;
    const Vec3 at = f.previous_camera.position + view_position(f.previous_camera, f, q, seen.depth);
    if (!on_same_plane(s.position, s.ng, at, film.depth, 0.01f) || dot(unpack_normal(seen.shading_normal), s.ns) < 0.9f)
        return false;
    light = from_half(metal::half3(r.previous_signals[pixel].diffuse.xyz), 1.0f / f.signal_scale);
    return true;
}

// A light sample that waits for its visibility.
struct PendingLight {
    bool valid;
    Vec3 origin;
    Vec3 to_light;  // all the way
    Vec3 radiance;  // that arrives if nothing is in between
};

// A path makes four decisions at every scattering event, numbered from 4 * depth on. Whether it goes on for the
// sake of a reflection is a fifth one, out of the reach of the others at any depth.
SORA_CONSTANT u32 kDimGoOn = 1024u;

// One scattering event at the end of a ray: returns the light that the surface itself sends back, chooses
// one light sample, and replaces the ray by the scattered one, which may be in another `medium`. `alive` tells whether
// there is one. No path is scattered more than `last` times. With `solid` the surface is taken for one without glass.
static Vec3 scatter_once(constant FastParams& f, constant FastBindings& r, RayHit hit, u32 depth, u32 last,
                         bool mirrored, bool solid, u32 key, float t, thread Vec3& origin, thread Vec3& direction, thread float& pdf,
                         thread Vec3& throughput, thread u32& medium, thread PendingLight& sample, thread bool& alive) {
    alive = sample.valid = false;
    if (kFog || (kGlass && hit.instance != kNoHit))
        throughput = throughput * transmitted(f, r, medium, origin, direction, hit.instance == kNoHit ? 1e30f : hit.distance);
    if (hit.instance == kNoHit) {
        Vec3 seen = sky(f, r, direction);
        if (kSun && in_sun(f.sky, direction)) seen = seen + f.sky.sun_radiance * light_share_of_sun(f, pdf);
        return throughput * seen;
    }
    const Vec3 wo = -direction;
    Surface s = surface_at(r, hit, wo, t);
    Material m = r.materials[s.material];
    if (kTextures) m = material_at(r, hit, s, direction, hit.distance * bounce_spread(pdf), t, false);
    if (kGlass && solid) m.transmission = 0.0f;
    Vec3 light = vec3(0.0f);
    if (s.cos_front > 0.0f && s.first_light != kNoLight) {
        light = throughput * m.emission *
                light_share_of_brdf(pdf, light_pdf_of_hit(r, s, hit), depth == 1u ? kLightShare : kBounceLightShare);
        if (kSpots && !is_black(light)) light = light * shape_of(r, r.instances[hit.instance], s.ng, wo, t);
    }
    const u32 dim = depth * 4u;
    // What the previous frame knows covers the diffuse part. The path goes on for the sake of the reflection
    // alone, and as rarely as that is weak.
    Vec3 known;
    float share = 1.0f;
    bool reflection_only = false;
    if (m.metallic < 1.0f && !is_black(diffuse_color(m)) && !(kGlass && m.transmission > 0.0f) &&
        cached_light(f, r, s, hit, mirrored, known)) {
        const float cos_o = dot(s.ns, wo);
        light = light + throughput * diffuse_color(m) * known * diffuse_part(m, cos_o);
        reflection_only = true;
        share = f_clamp(max_component(throughput * specular_part(m, cos_o)), kLeastSurvival, 1.0f);
        if (!is_glossy(m)) share = 0.0f;
    }
    if (depth >= last || !scatters(m) || path_sample(key, kDimGoOn + depth).x >= share) return light;
    FastPoint x = fast_point(s.position, s.ng, s.ns, wo, m);
    if (reflection_only) {
        x.brdf = without_diffuse(x.brdf);
    }
    origin = sample.origin = x.origin;
    const float opaque = kGlass ? 1.0f - m.transmission : 1.0f;
    // One shadow ray for the lamps or the sun.
    float sun_share = 0.0f, lamp_share = 1.0f;
    bool to_sun = false;
    if (kSun) {
        sun_share = f.light_count == 0u ? 1.0f : f.sky.sun_share / (f.sky.sun_share + f.sky.lamp_share);
        to_sun = path_sample(key, kDimSunLater + depth * 2u).x < sun_share;
        lamp_share = 1.0f - sun_share;
    }
    if (kSun && to_sun && (!kGlass || opaque > 0.0f)) {
        const SunLight sun = sun_light(f, x, path_sample(key, kDimSunLater + depth * 2u + 1u));
        sample.valid = sun.valid;
        sample.to_light = sun.direction * kSunDistance;
        sample.radiance = throughput * (diffuse_color(m) * sun.diffuse + sun.specular) * (1.0f / (share * sun_share));
        if (kGlass) sample.radiance = sample.radiance * opaque;
        if (kAirMatters && sample.valid)
            sample.radiance = sample.radiance * transmitted(f, r, medium, x.origin, sun.direction, 1e30f);
    }
    LightPick c;
    c.light = kNoLight;
    if (!to_sun && (!kGlass || opaque > 0.0f))
        c = choose_light(f, r, x, kBounceCandidates, kBounceLightShare, path_sample(key, dim), path_sample(key, dim + 1u), t);
    if (c.light != kNoLight) {
        const LightTriangle l = shaped(r, light_at(r, c.light, t, c.b1, c.b2), c.light, c.b1, c.b2, x.origin, t);
        const LightContribution value = light_contribution(x, l, c.b1, c.b2, kBounceLightShare);
        sample.valid = value.target > 0.0f;
        sample.to_light = value.direction * value.distance;
        sample.radiance =
            throughput * (diffuse_color(m) * value.diffuse + value.specular) * l.emission * (c.weight / (share * lamp_share));
        if (kGlass) sample.radiance = sample.radiance * opaque;
        if (kAirMatters && sample.valid)
            sample.radiance = sample.radiance * transmitted(f, r, medium, x.origin, value.direction, value.distance);
    }
    Sample2 lobe = path_sample(key, dim + 2u);
    if (kGlass && lobe.x < m.transmission) {
        const GlassSample g = sample_glass(s.ng, s.ns, wo, s.cos_front > 0.0f ? 1.0f / m.ior : m.ior, lobe.x / m.transmission);
        if (g.refracted) {
            throughput = throughput * m.base_color;
            origin = offset_origin(s.position, -s.ng);
            medium = s.cos_front > 0.0f ? s.material + 1u : 0u;
        }
        const float survival = f_clamp(max_component(throughput), kLeastSurvival, 1.0f);
        if (is_black(throughput) || lobe.y >= survival) return light;
        direction = g.wi;
        pdf = kDeltaPdf;
        throughput = throughput / survival;
        alive = true;
        return light;
    }
    if (kGlass) lobe.x = (lobe.x - m.transmission) / opaque;
    const Vec3 wi = sample_direction(x.brdf, lobe.x, path_sample(key, dim + 3u));
    direction = to_world(x.basis, wi);
    if (!(x.brdf.wo.z > 0.0f && wi.z > 0.0f && dot(s.ng, direction) > 0.0f)) return light;
    const BrdfTerms terms = eval_brdf_terms(m, x.brdf, wi);
    const Vec3 carried = throughput * (diffuse_color(m) * terms.diffuse + terms.specular) * (wi.z / (terms.pdf * share));
    const float survival = f_clamp(max_component(carried), kLeastSurvival, 1.0f);
    if (!(terms.pdf > 0.0f) || is_black(carried) || lobe.y >= survival) return light;
    pdf = terms.pdf;
    throughput = carried / survival;
    alive = true;
    return light;
}

// Rounds only once: the sum of two halves may exceed what a half can hold.
static void add_arrived(device PathSlot& slot, Vec3 light, float scale) {
    slot.arrived = to_half(from_half(slot.arrived, 1.0f) + light * scale, 1.0f);
}

// The first scattering events of all paths, one per dispatch.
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
        const RayHit hit = r.hits[i];
        device PathSlot& slot = r.slots[ray.slot];
        const PathName name = path_name(f, r, pass, ray.slot);
        if (pass.depth == 1u && hit.instance != kNoHit)
            slot.nearness = to_half(nearness(r.surfaces[name.pixel].depth, hit.distance));
        Vec3 origin, direction = unpack_normal(ray.direction), throughput = from_half(ray.throughput, 1.0f);
        if (kAirMatters) origin = ray.origin;
        float pdf = ray.brdf_pdf;
        u32 medium = kGlass ? u32(ray.medium) : 0u;
        const float t = time_of(f, r, name);
        PendingLight sample;
        const bool mirrored = pass.depth == 1u && slot.diffuse_weight == 0.0h;
        const Vec3 light = scatter_once(f, r, hit, pass.depth, f.max_bounces, mirrored, false, path_key(f, name), t, origin,
                                        direction, pdf, throughput, medium, sample, alive);
        lit = sample.valid;
        if (lit) {
            shadow.origin = sample.origin;
            shadow.slot = ray.slot;
            shadow.to_light = sample.to_light;
            shadow.shutter_t = t;
            shadow.radiance = to_half(sample.radiance, f.signal_scale);
            shadow.pad0 = 0.0h;
        }
        if (alive) next = scattered_ray(origin, ray.slot, direction, pdf, throughput, medium);
        if (!is_black(light))  // most rays end on something that does not shine
            add_arrived(slot, light, f.signal_scale);
    }
    const u32 at = append({&group_totals[0], &group_bases[0], lane}, &counters[pass.in_queue ^ 1u], alive ? 1u : 0u);
    if (alive) r.rays[pass.in_queue ^ 1u][at] = next;
    const u32 shadow_at = append({&group_totals[1], &group_bases[1], lane}, &counters[kShadowCount], lit ? 1u : 0u);
    if (lit) r.shadow_rays[shadow_at] = shadow;
}

// What the fog on the way of each ray adds to its path. The light that it takes away is up to scatter_once(). Exists only
// for scenes with fog, and runs on its own: a slot takes light from one thread at a time.
kernel void fast_medium(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        u32 i [[thread_position_in_grid]]) {
    u32 shadow_rays = 0u;
    if (i < atomic_load_explicit(&counters[pass.in_queue], memory_order_relaxed)) {
        const PathRay ray = r.rays[pass.in_queue][i];
        if (!kGlass || ray.medium == 0u) {
            const PathName name = path_name(f, r, pass, ray.slot);
            const RayHit hit = r.hits[i];
            const Vec3 light = fog_on_the_way(f, r, tlas, ray.origin, unpack_normal(ray.direction),
                                              hit.instance == kNoHit ? 1e30f : hit.distance, time_of(f, r, name),
                                              pass.depth, path_key(f, name), hole_key(name.pixel, name.sample, 0u),
                                              shadow_rays);
            if (!is_black(light)) add_arrived(r.slots[ray.slot], from_half(ray.throughput, 1.0f) * light, f.signal_scale);
        }
    }
    shadow_rays = metal::simd_sum(shadow_rays);
    if (metal::simd_is_first() && shadow_rays > 0u)
        atomic_fetch_add_explicit(&counters[kShadowRays], shadow_rays, memory_order_relaxed);
}

// All that is left of the paths, in one go. Few get this far, and a dispatch for each scattering event
// would keep the whole GPU waiting for a handful of rays.
kernel void fast_finish(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        u32 i [[thread_position_in_grid]]) {
    u32 path_rays = 0, shadow_rays = 0;
    if (i < atomic_load_explicit(&counters[pass.in_queue], memory_order_relaxed)) {
        const PathRay ray = r.rays[pass.in_queue][i];
        device PathSlot& slot = r.slots[ray.slot];
        const PathName name = path_name(f, r, pass, ray.slot);
        const u32 key = path_key(f, name);
        const float t = time_of(f, r, name);
        Vec3 origin = ray.origin, direction = unpack_normal(ray.direction);
        Vec3 throughput = from_half(ray.throughput, 1.0f), sum = vec3(0.0f);
        float pdf = ray.brdf_pdf;
        u32 medium = kGlass ? u32(ray.medium) : 0u;
        bool alive = true;
        for (u32 depth = pass.depth; alive; ++depth) {
            const RayHit hit =
                trace_closest(f, r, tlas, origin, direction, t, hole_key(name.pixel, name.sample, path_segment(depth)));
            ++path_rays;
            if (kFog && medium == 0u)
                sum = sum + throughput * fog_on_the_way(f, r, tlas, origin, direction,
                                                        hit.instance == kNoHit ? 1e30f : hit.distance, t, depth, key,
                                                        hole_key(name.pixel, name.sample, 0u), shadow_rays);
            PendingLight sample;
            sum = sum + scatter_once(f, r, hit, depth, f.max_bounces, false, false, key, t, origin, direction, pdf,
                                     throughput, medium, sample, alive);
            if (!sample.valid) continue;
            ++shadow_rays;
            const float distance = length(sample.to_light);
            if (visible(f, r, tlas, sample.origin, sample.to_light / distance, distance, t,
                        hole_key(name.pixel, name.sample, light_segment(depth))))
                sum = sum + sample.radiance;
        }
        add_arrived(slot, sum, f.signal_scale);
    }
    // The first ray of each path has been counted with its queue.
    path_rays = metal::simd_sum(path_rays - metal::min(path_rays, 1u));
    shadow_rays = metal::simd_sum(shadow_rays);
    if (metal::simd_is_first() && path_rays + shadow_rays > 0u) {
        atomic_fetch_add_explicit(&counters[kPathRays], path_rays, memory_order_relaxed);
        atomic_fetch_add_explicit(&counters[kShadowRays], shadow_rays, memory_order_relaxed);
    }
}

// A path has at most one shadow ray per scattering event, so no two threads write the same slot.
kernel void fast_shadow(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        u32 i [[thread_position_in_grid]]) {
    if (i >= atomic_load_explicit(&counters[kShadowPending], memory_order_relaxed)) return;
    device const ShadowRay& s = r.shadow_rays[i];
    const Vec3 to_light = s.to_light;
    const float distance = length(to_light);
    const PathName name = path_name(f, r, pass, s.slot);
    if (!visible(f, r, tlas, s.origin, to_light / distance, distance, s.shutter_t,
                 hole_key(name.pixel, name.sample, light_segment(pass.depth - 1u))))
        return;
    if (s.shutter_t != time_of(f, r, name))
        atomic_fetch_add_explicit(&counters[kTimeMismatchCount], 1u, memory_order_relaxed);
    add_arrived(r.slots[s.slot], from_half(s.radiance, 1.0f), 1.0f);
}

// The same for the light samples of the first hits: what is hidden goes out.
// A kernel that does nothing but trace runs much faster than one that also has a surface to keep in its registers.
kernel void fast_direct(constant FastParams& f [[buffer(kFastBufParams)]],
                        constant FastBindings& r [[buffer(kFastBufBindings)]],
                        constant FastPass& pass [[buffer(kFastBufPass)]],
                        Tlas tlas [[buffer(kFastBufTlas)]],
                        device atomic_uint* counters [[buffer(kFastBufCounters)]],
                        u32 i [[thread_position_in_grid]]) {
    if (i >= atomic_load_explicit(&counters[kDirectCount], memory_order_relaxed)) return;
    device const DirectRay& s = r.direct_rays[i];
    const Vec3 to_light = s.to_light;
    const float distance = length(to_light);
    device PathSlot& slot = r.slots[s.slot];
    const PathName name = path_name(f, r, pass, s.slot);
    if (!visible(f, r, tlas, s.origin, to_light / distance, distance, time_of(f, r, name),
                 hole_key(name.pixel, name.sample, light_segment(0u))))
        slot.diffuse = slot.specular = metal::half3(0.0h);
}

// --- The veil -----------------------------------------------------------------------------------------

static bool finite(Vec3 v) {
    return ((float_bits(v.x) & 0x7f800000u) != 0x7f800000u) && ((float_bits(v.y) & 0x7f800000u) != 0x7f800000u) &&
           ((float_bits(v.z) & 0x7f800000u) != 0x7f800000u);
}
static bool any_nan(Vec3 v) { return is_nan_bits(v.x) || is_nan_bits(v.y) || is_nan_bits(v.z); }

struct RayCounts {
    u32 path, shadow;
};

// Light that comes along a ray, by a path of its own with no filter behind it. If the first surface is known already, `hit`
// tells it; then the result is what that reflects, without its own light and without what it lets pass if it is glass in
// part. `depth` is at least one: light samples at the first hits of other paths have weights of their own. `reach` is the
// length of the first ray.
static Vec3 follow_path(constant FastParams& f, constant FastBindings& r, Tlas tlas, bool known, RayHit hit, u32 depth,
                        u32 last, Vec3 origin, Vec3 direction, u32 medium, u32 key, HoleKey hole, float t,
                        thread RayCounts& rays, thread float& reach) {
    Vec3 sum = vec3(0.0f), throughput = vec3(1.0f);
    reach = -1.0f;
    float pdf = known ? 0.0f : kDeltaPdf;
    if (known) hit.distance = 0.0f;  // whatever is on the way has been taken care of
    bool alive = true;
    for (; alive; ++depth) {
        if (!known) {
            hole.segment = path_segment(depth);
            hit = trace_closest(f, r, tlas, origin, direction, t, hole);
            ++rays.path;
            if (reach < 0.0f) reach = hit.instance == kNoHit ? 1e6f : hit.distance;
            if (kFog && medium == 0u)
                sum = sum + throughput * fog_on_the_way(f, r, tlas, origin, direction,
                                                        hit.instance == kNoHit ? 1e30f : hit.distance, t, depth, key, hole,
                                                        rays.shadow);
        }
        PendingLight sample;
        sum = sum + scatter_once(f, r, hit, depth, last, false, known, key, t, origin, direction, pdf, throughput, medium, sample,
                                 alive);
        if (known) reach = 0.0f;
        known = false;
        if (!sample.valid) continue;
        ++rays.shadow;
        const float distance = length(sample.to_light);
        hole.segment = light_segment(depth);
        if (visible(f, r, tlas, sample.origin, sample.to_light / distance, distance, t, hole)) sum = sum + sample.radiance;
    }
    return sum;
}

// Collects the veil along the way to the surface of a pixel: the light of lamps in the fog, and one of the branches that
// light may take at glass, which are chosen by how much of it takes them.
struct VeilBranches {
    constant FastParams& f;
    constant FastBindings& r;
    Tlas tlas;
    float t;
    Sample2 pick, point;
    float along;
    HoleKey hole;
    Vec3 light;
    Selection selection;
    Branch chosen;
    float target;
    thread RayCounts& rays;

    void add(Branch b) {
        const float weight = max_component(b.throughput);
        selection = select(selection, weight);
        if (!selection.taken) return;
        chosen = b;
        target = weight;
    }
    void segment(Vec3 origin, Vec3 direction, float end, Vec3 weight, u32 events) {
        if (events >= f.max_bounces || f.light_count == 0u) return;
        hole.segment = fog_segment(events, 0u);
        const Vec3 found = fog_light(f, r, tlas, origin, direction, end, t, kFogCandidates, rotate_r2(pick, events),
                                     rotate_r2(point, events), fraction(along + float(events) * 0.61803399f), hole, rays.shadow);
        light = light + weight * f.fog.scatter_albedo * found;
    }
};

// The light of one frame, and what is known of its noise.
struct VeilSum {
    Vec3 light;
    float mean, squares;
    void add(Vec3 v) {
        const float level = luminance(v);
        light = light + v;
        mean += level;
        squares += level * level;
    }
};
static void store_veil(constant FastParams& f, constant FastBindings& r, device atomic_uint* counters, u32 pixel, VeilSum sum,
                       float near, RayCounts rays) {
    const float share = 1.0f / float(f.veil_samples), unit = f.signal_scale * share;
    if (!finite(sum.light)) {
        atomic_fetch_add_explicit(&counters[any_nan(sum.light) ? kNanCount : kInfCount], 1u, memory_order_relaxed);
        sum = {vec3(0.0f), 0.0f, 0.0f};
    }
    VeilHistory fresh;
    fresh.color = metal::half4(to_half(sum.light, unit), 0.0h);
    fresh.near = near;
    fresh.pad0 = 0.0f;
    fresh.mean = sum.mean * unit;
    fresh.squares = sum.squares * unit * f.signal_scale;
    r.veil_history[pixel] = fresh;
    r.veil[0][pixel] = fresh.color;
    rays.path = metal::simd_sum(rays.path);
    rays.shadow = metal::simd_sum(rays.shadow);
    if (metal::simd_is_first() && rays.path + rays.shadow > 0u) {
        atomic_fetch_add_explicit(&counters[kPathRays], rays.path, memory_order_relaxed);
        atomic_fetch_add_explicit(&counters[kShadowRays], rays.shadow, memory_order_relaxed);
    }
}
struct VeilRandom {
    Sample2 pick, point, along;
    HoleKey hole;
};
static VeilRandom veil_random(constant FastParams& f, metal::uint2 g, u32 k) {
    const u32 code = morton_code(g.x, g.y), number = f.first_sample * kVeilSamples + k;
    return {sample_2d_screen(f.seed, code, number, kDimVeil * 4u), sample_2d_screen(f.seed, code, number, (kDimVeil + 1u) * 4u),
            sample_2d_screen(f.seed, code, number, (kDimVeil + 2u) * 4u),
            hole_key(g.y * f.width + g.x, kVeilRay + (number & 0xffffffu), 0u)};
}

// Fog in front of the pixels that show no glass, which are most of them.
kernel void fast_veil(constant FastParams& f [[buffer(kFastBufParams)]],
                      constant FastBindings& r [[buffer(kFastBufBindings)]],
                      Tlas tlas [[buffer(kFastBufTlas)]],
                      device atomic_uint* counters [[buffer(kFastBufCounters)]],
                      metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    if (kGlass && r.looks[pixel].glass != 0u) return;  // see fast_veil_glass()
    VeilSum sum = {vec3(0.0f), 0.0f, 0.0f};
    RayCounts rays = {0u, 0u};
    if (kFog && f.max_bounces > 0u && f.light_count > 0u) {
        const Vec3 direction =
            camera_direction(f.camera, float(g.x) + 0.5f, float(g.y) + 0.5f, float(f.width), float(f.height));
        const float t = frame_sample(f, g, kDimSurfaceTime).x, depth = r.surfaces[pixel].depth;
        const float end = depth > 0.0f ? depth / dot(direction, f.camera.forward) : 1e30f;
        for (u32 k = 0; k < f.veil_samples; ++k) {
            VeilRandom u = veil_random(f, g, k);
            u.hole.segment = fog_segment(0u, 0u);
            sum.add(f.fog.scatter_albedo * fog_light(f, r, tlas, f.camera.position, direction, end, t, kFogCandidates, u.pick,
                                                     u.point, u.along.x, u.hole, rays.shadow));
        }
    }
    store_veil(f, r, counters, pixel, sum, 0.0f, rays);
}

// The same for pixels that show glass, on every part of the way through it, and one of its branches.
kernel void fast_veil_glass(constant FastParams& f [[buffer(kFastBufParams)]],
                            constant FastBindings& r [[buffer(kFastBufBindings)]],
                            Tlas tlas [[buffer(kFastBufTlas)]],
                            device atomic_uint* counters [[buffer(kFastBufCounters)]],
                            metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    if (r.looks[pixel].glass == 0u) return;
    const Vec3 direction = camera_direction(f.camera, float(g.x) + 0.5f, float(g.y) + 0.5f, float(f.width), float(f.height));
    const float t = frame_sample(f, g, kDimSurfaceTime).x;
    VeilSum sum = {vec3(0.0f), 0.0f, 0.0f};
    RayCounts rays = {0u, 0u};
    float near = 0.0f, near_weight = 0.0f;
    for (u32 k = 0; k < f.veil_samples; ++k) {
        const VeilRandom u = veil_random(f, g, k);
        VeilBranches way = {f, r, tlas, t, u.pick, u.point, u.along.x, u.hole, vec3(0.0f), begin_selection(u.along.y),
                            {}, 0.0f, rays};
        // The same way as in fast_gbuffer(), whose random numbers for holes these are.
        const Sight sight = look_along(f, r, tlas, direction, t, false, hole_key(pixel, kCentreRay, 0u), way);
        rays.path += sight.events + 1u;
        if (way.target > 0.0f) {
            const Branch b = way.chosen;
            const u32 before = b.on_surface ? 1u : 0u;
            float reach = 0.0f;
            const Vec3 light = b.throughput * follow_path(f, r, tlas, b.on_surface, b.hit, b.event + before,
                                                          f.max_bounces + before, b.origin, b.direction, b.medium,
                                                          pcg3d(pixel, u.hole.sample, f.seed).y, u.hole, t, rays, reach);
            const float weight = luminance(light) + 1e-6f;
            near += weight / f_max(b.distance + reach, 1e-3f);
            near_weight += weight;
            way.light = way.light + light * contribution_weight(way.selection.sum, way.target);
        }
        sum.add(way.light);
    }
    store_veil(f, r, counters, pixel, sum, near_weight > 0.0f ? near / near_weight : 0.0f, rays);
}

// --- Per-pixel sums -----------------------------------------------------------------------------------

// The samples that a pixel has got in this frame, up to the round of `pass`: sums over its two chains.
struct FreshSamples {
    Vec3 diffuse[2], specular[2];
    float counts[2];
    Nearness nearness;
    metal::half2 direct;  // see FastBindings::direct
    u32 nans, infs;       // samples that are left out
};

// Round 0 holds the regular samples next to the first extra ones. What later rounds find in `means` is the work of
// fast_collect() after the round before.
static FreshSamples fresh_samples(constant FastParams& f, constant FastBindings& r, constant FastPass& pass,
                                  u32 pixel) {
    FreshSamples out;
    out.diffuse[0] = out.diffuse[1] = out.specular[0] = out.specular[1] = vec3(0.0f);
    out.counts[0] = out.counts[1] = 0.0f;
    out.direct = 0.0h;
    out.nans = out.infs = 0u;
    float near = 0.0f, near_weight = 0.0f;
    if (pass.round > 0u) {
        const ChainMeans s = r.means[pixel];
        const Nearness n = r.sum_nearness[pixel];
        out.counts[0] = float(s.count_a);
        out.counts[1] = float(s.count_b);
        out.diffuse[0] = from_half(s.diffuse_a, out.counts[0]);
        out.diffuse[1] = from_half(s.diffuse_b, out.counts[1]);
        out.specular[0] = from_half(s.specular_a, out.counts[0]);
        out.specular[1] = from_half(s.specular_b, out.counts[1]);
        near = float(n.sum);
        near_weight = float(n.weight);
    }
    SlotRange range;
    range.first = range.count = 0u;
    if (pass.at_most > 0u) range = r.extra_ranges[pixel];
    const u32 regular = pass.round == 0u ? f.spp : 0u, count = regular + range.count;
    for (u32 k = 0; k < count; ++k) {
        const u32 index = k < regular ? pixel * f.spp + k : range.first + (k - regular);
        const PathSlot s = r.slots[index];
        if (k == 0u && regular > 0u)
            out.direct = metal::half2(to_half(luminance(from_half(s.diffuse, 1.0f))),
                                      to_half(luminance(from_half(s.specular, 1.0f))));
        const Vec3 arrived = from_half(s.arrived, 1.0f), reflected = arrived * from_half(s.specular_weight, 1.0f);
        const Vec3 d = from_half(s.diffuse, 1.0f) + arrived * float(s.diffuse_weight);
        const Vec3 c = from_half(s.specular, 1.0f) + reflected;
        if (!finite(d) || !finite(c)) {
            if (any_nan(d) || any_nan(c)) ++out.nans;
            else ++out.infs;
            continue;
        }
        const u32 chain = path_name(f, r, pass, index).sample & 1u;
        out.diffuse[chain] = out.diffuse[chain] + d;
        out.specular[chain] = out.specular[chain] + c;
        out.counts[chain] += 1.0f;
        const float reach = luminance(from_half(s.specular_weight, 1.0f)), n = float(s.nearness);
        near += reach * n * n * n * n;
        near_weight += reach * n * n * n;
    }
    // The mean of the two chains, in half precision like most of what it is made of, often lies midway between two such
    // numbers. It is only rounded up as often as down if the means of the chains have no digits beyond those.
    for (u32 k = 0; k < 2u; ++k) {
        const float n = f_max(out.counts[k], 1.0f), share = 1.0f / n;
        out.diffuse[k] = from_half(to_half(out.diffuse[k], share), n);
        out.specular[k] = from_half(to_half(out.specular[k], share), n);
    }
    out.nearness.sum = to_half(near);
    out.nearness.weight = to_half(near_weight);
    return out;
}
static void count_invalid(device atomic_uint* counters, FreshSamples s) {
    if (s.nans > 0u) atomic_fetch_add_explicit(&counters[kNanCount], s.nans, memory_order_relaxed);
    if (s.infs > 0u) atomic_fetch_add_explicit(&counters[kInfCount], s.infs, memory_order_relaxed);
}

// Keeps the samples of a round, whose slots the next one needs. fast_temporal() reads those of the last round itself.
kernel void fast_collect(constant FastParams& f [[buffer(kFastBufParams)]],
                         constant FastBindings& r [[buffer(kFastBufBindings)]],
                         constant FastPass& pass [[buffer(kFastBufPass)]],
                         device atomic_uint* counters [[buffer(kFastBufCounters)]],
                         metal::uint2 g [[thread_position_in_grid]]) {
    const u32 pixel = g.y * f.width + g.x;
    if (r.surfaces[pixel].depth <= 0.0f) return;
    const FreshSamples s = fresh_samples(f, r, pass, pixel);
    const float share_a = 1.0f / f_max(s.counts[0], 1.0f), share_b = 1.0f / f_max(s.counts[1], 1.0f);
    ChainMeans mean;
    mean.diffuse_a = to_half(s.diffuse[0], share_a);
    mean.diffuse_b = to_half(s.diffuse[1], share_b);
    mean.specular_a = to_half(s.specular[0], share_a);
    mean.specular_b = to_half(s.specular[1], share_b);
    mean.count_a = to_half(s.counts[0]);  // whole numbers, see kMaxFastSpp
    mean.count_b = to_half(s.counts[1]);
    r.means[pixel] = mean;
    r.sum_nearness[pixel] = s.nearness;
    if (pass.round == 0u) r.direct[pixel] = s.direct;
    count_invalid(counters, s);
}
