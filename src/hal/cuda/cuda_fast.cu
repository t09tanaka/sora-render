#include "hal/cuda/cuda_backend.hpp"
#include "sora/shared/coverage.h"
#include "sora/shared/filter.h"
#include "sora/shared/restir.h"

namespace sora::hal::gpu {
namespace {

struct Previous {
    CameraBasis camera;
    const PrimaryHit* primary;
    const Reservoir* reservoirs;
    const Vec3* color;
    const float* count;
    const u32* extra;
};

__device__ bool compatible(PrimaryHit a, PrimaryHit b) {
    return a.hit.instance != kNoHit && a.hit.instance == b.hit.instance && a.front == b.front &&
           dot(a.normal, b.normal) > 0.9f && on_same_plane(a.position, a.normal, b.position, a.hit.distance, 0.01f);
}

__device__ u32 neighbor(FrameParams p, int x, int y) {
    if (x < 0 || y < 0 || x >= int(p.width) || y >= int(p.height)) return kNoHit;
    return y * p.width + x;
}

__device__ u32 reproject(FrameParams p, Previous prev, PrimaryHit a) {
    if (!prev.primary || a.hit.instance == kNoHit) return kNoHit;
    const auto q = camera_project(prev.camera, a.position, p.width, p.height);
    if (!(q.depth > 0 && q.x >= 0 && q.y >= 0 && q.x < p.width && q.y < p.height)) return kNoHit;
    const u32 i = u32(q.y) * p.width + u32(q.x);
    return compatible(a, prev.primary[i]) ? i : kNoHit;
}

__global__ void primary(FrameData f, Previous prev, u32 minimum, bool adaptive) {
    const auto p = f.params;
    const u32 i = index();
    if (i >= p.width * p.height) return;
    const Vec3 d = camera_direction(p.camera, i % p.width + 0.5f, i / p.width + 0.5f, p.width, p.height);
    PrimaryHit a{};
    a.time = sample_2d(p.sampler, p.seed, i, 0, kDimTime).x;
    a.hit = closest(f.world, p.camera.position, d, 1e30f, a.time);
    if (a.hit.instance != kNoHit) {
        const auto s = surface(f.world, a.hit, -d, a.time);
        a.position = s.position;
        a.normal = s.normals.shading;
        a.front = s.normals.front;
    }
    a.samples = p.total_spp;
    if (adaptive && prev.primary) {
        const u32 q = reproject(p, prev, a);
        a.samples = q == kNoHit ? (minimum < 4 ? 4 : minimum) : minimum + prev.extra[q];
        if (a.samples > p.total_spp) a.samples = p.total_spp;
    }
    atomicAdd(&f.counts->samples, static_cast<unsigned long long>(a.samples));
    atomicAdd(&f.counts->paths, static_cast<unsigned long long>(a.samples));
    f.primary[i] = a;
}

__device__ TargetPoint target(World w, PrimaryHit a, CameraBasis camera) {
    const Vec3 wo = normalize(camera.position - a.position);
    const auto s = surface(w, a.hit, wo, a.time);
    const auto m = w.materials[w.instances[a.hit.instance].material];
    return target_point(shading_point(a.position, s.normals.geometric, a.normal, wo, m));
}

__device__ float evaluate(World w, TargetPoint x, Reservoir r, float t) {
    if (r.light == kNoLight) return 0;
    return light_target(x, light_at(w, r.light, t), r.b1, r.b2, 1);
}

__global__ void reservoirs(FrameData f, Previous prev) {
    const auto p = f.params;
    const u32 i = index();
    if (i >= p.width * p.height) return;
    Reservoir r = empty_reservoir();
    f.reservoirs[i] = r;
    const auto a = f.primary[i];
    if (a.hit.instance == kNoHit) return;
    const auto m = f.world.materials[f.world.instances[a.hit.instance].material];
    if (m.metallic == 0 && m.specular == 0 && is_black(m.base_color)) return;
    const TargetPoint here = target(f.world, a, p.camera);
    constexpr u32 candidates = 8;
    const auto u = sample_2d(p.sampler, p.seed, i, 0, 512);
    Selection choice = begin_selection(u.x);
    for (u32 j = 0; j < candidates; ++j) {
        const auto pick = sample_2d(p.sampler, p.seed, i, j, 513);
        const auto b = sample_triangle(sample_2d(p.sampler, p.seed, i, j, 514));
        const u32 id = light_slot(pick.x, p.light_count).index;
        const float value = light_target(here, light_at(f.world, id, a.time), b.x, b.y, 1);
        // Uniform proposal over triangles and normalized area.
        choice = select(choice, value * (float(p.light_count) / candidates));
        if (choice.taken) r = {id, b.x, b.y, 0, value, 0};
    }
    r.count = candidates;
    r.weight = contribution_weight(choice.sum, r.target);

    // One reprojected neighbor contributes both spatial and temporal reuse.
    // Test visibility only after selection, never when storing the reservoir.
    u32 q = prev.reservoirs ? reproject(p, prev, a) : kNoHit;
    if (q != kNoHit) {
        const auto jitter = sample_2d(p.sampler, p.seed, i, 0, 515);
        const u32 j = neighbor(p, int(q % p.width) + int(7 * jitter.x) - 3,
                               int(q / p.width) + int(7 * jitter.y) - 3);
        if (j != kNoHit && compatible(a, prev.primary[j])) q = j;
        const Reservoir old = prev.reservoirs[q];
        const float count = f_min(64, old.count);
        if (count > 0) {
            const auto there = target(f.world, prev.primary[q], prev.camera);
            const float cross_new = evaluate(f.world, there, r, a.time);
            const float cross_old = evaluate(f.world, here, old, a.time);
            const float mine = mis_balance(r.count * r.target, count * cross_new) * r.target * r.weight;
            const float theirs = mis_balance(count * old.target, r.count * cross_old) * cross_old * old.weight;
            choice = select(select(begin_selection(u.y), mine), theirs);
            if (choice.taken) r = {old.light, old.b1, old.b2, 0, cross_old, 0};
            r.count = candidates + count;
            r.weight = contribution_weight(choice.sum, r.target);
        }
    }
    f.reservoirs[i] = r;
}

__global__ void temporal(FrameData f, Previous prev, Vec3* history, float* counts, u32* extra) {
    const auto p = f.params;
    const u32 i = index();
    if (i >= p.width * p.height) return;
    const auto a = f.primary[i];
    const u32 q = reproject(p, prev, a);
    Vec3 color = f.film[i];
    float samples = a.samples;
    extra[i] = 0;
    if (q != kNoHit) {
        const auto m = f.world.materials[f.world.instances[a.hit.instance].material];
        // Choose next frame's budget from this frame's innovation. A
        // decision made before sampling cannot favor bright paths.
        const float delta = f_abs(luminance(color - prev.color[q]));
        const float relative = delta / (1e-4f + luminance(color + prev.color[q]));
        extra[i] = u32(f_min(8, relative * relative * 8));
        const float kept = f_min(prev.count[q], specular_memory(m.roughness));
        samples += kept;
        color = lerp(color, prev.color[q], kept / samples);
    }
    history[i] = color;
    counts[i] = samples;
}

// Symmetric weights, with rejected weight returned to the center. Each
// neighboring pair exchanges equal amounts of light, including at borders.
__global__ void atrous(FrameData f, const Vec3* src, Vec3* dst, int step) {
    const auto p = f.params;
    const u32 i = index();
    if (i >= p.width * p.height) return;
    const auto a = f.primary[i];
    const Vec3 center = src[i];
    Vec3 color{};
    float left = 1;
    if (a.hit.instance != kNoHit) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                if (!x && !y) continue;
                const u32 q = neighbor(p, int(i % p.width) + x * step, int(i / p.width) + y * step);
                if (q == kNoHit) continue;
                const auto b = f.primary[q];
                if (!compatible(a, b) || !compatible(b, a)) continue;
                const float scale = 1e-4f + luminance(center + src[q]);
                const float diff = luminance(center - src[q]) / scale;
                const float weight = (x && y ? 0.0625f : 0.125f) * f_exp(-4 * diff * diff);
                color = color + src[q] * weight;
                left -= weight;
            }
        }
    }
    dst[i] = color + center * left;
}

__device__ float edge(FilmPoint a, FilmPoint b, float x, float y) {
    return crossing_area(cross_row(a.x - x, a.y - y, b.x - x, b.y - y));
}

// Integrate a front-facing, unoccluded light at a silhouette. Other edges
// use subpixel visibility and take the filtered signal of the matching side.
__device__ float light_area(FrameData f, u32 instance, float x, float y, float time) {
    const auto p = f.params;
    float area = 0;
    for (u32 j = f.world.instances[instance].first_light; j < p.light_count; ++j) {
        const auto l = f.world.lights[j];
        if (l.instance != instance) break;
        const auto tri = triangle(f.world, instance, l.primitive, time);
        if (dot(tri.normal(), p.camera.position - tri.a) <= 0) continue;
        const auto a = camera_project(p.camera, tri.a, p.width, p.height);
        const auto b = camera_project(p.camera, tri.b, p.width, p.height);
        const auto c = camera_project(p.camera, tri.c, p.width, p.height);
        if (a.depth <= 0 || b.depth <= 0 || c.depth <= 0) return -1;
        area += f_abs(edge(a, b, x, y) + edge(b, c, x, y) + edge(c, a, x, y));
    }
    return area;
}

__global__ void coverage(FrameData f, const Vec3* src, bool motion) {
    const auto p = f.params;
    const u32 i = index();
    if (i >= p.width * p.height) return;
    const int x = i % p.width, y = i / p.width;
    const auto a = f.primary[i];
    f.film[i] = src[i];
    bool boundary = false, complex = false;
    u32 light = kNoHit, other = kNoHit;
    float nearest = 1e30f, far_light = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const u32 j = neighbor(p, x + dx, y + dy);
            if (j == kNoHit) continue;
            const auto b = f.primary[j];
            const u32 id = b.hit.instance;
            if (a.hit.instance != id || a.front != b.front) boundary = true;
            if (id != kNoHit && b.front && f.world.instances[id].first_light != kNoLight) {
                if (light != kNoHit && light != id) complex = true;
                light = id;
                far_light = f_max(far_light, b.hit.distance);
            } else {
                nearest = f_min(nearest, b.hit.distance);
                if (other == kNoHit || j == i) other = j;
            }
        }
    }
    if (!boundary) return;
    if (light != kNoHit && !complex && other != kNoHit && nearest > far_light) {
        const auto m = f.world.materials[f.world.instances[light].material];
        if (m.metallic == 0 && m.specular == 0 && is_black(m.base_color)) {
            const int times = motion ? 16 : 1;
            float sum = 0;
            for (int j = 0; j < times; ++j) {
                const float area = light_area(f, light, x, y, (j + 0.5f) / times);
                if (area < 0 || area > 1.0001f) { complex = true; break; }
                sum += area;
            }
            if (!complex) {
                f.film[i] = lerp(src[other], m.emission, f_min(1, sum / times));
                return;
            }
        }
    }
    const u32 taps = light != kNoHit ? 64 : motion ? 32 : 8;
    const auto u = sample_2d(p.sampler, p.seed, i, 0, kDimFilm);
    Vec3 sum{};
    for (u32 k = 0; k < taps; ++k) {
        const auto tap = sample_in_pixel({u.x, u.y, a.time}, k);
        const auto d = camera_direction(p.camera, x + tap.x, y + tap.y, p.width, p.height);
        const auto h = closest(f.world, p.camera.position, d, 1e30f, tap.z);
        Vec3 color = p.environment;
        if (h.instance != kNoHit) {
            const auto s = surface(f.world, h, -d, tap.z);
            color = s.normals.front ? f.world.materials[f.world.instances[h.instance].material].emission : vec3(0);
            float best = 1e30f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const u32 j = neighbor(p, x + dx, y + dy);
                    if (j == kNoHit) continue;
                    const auto b = f.primary[j];
                    if (b.hit.instance != h.instance || b.front != s.normals.front) continue;
                    const float dist = length(s.position - b.position);
                    if (dist < best) { best = dist; color = src[j]; }
                }
            }
        }
        sum = sum + color;
    }
    atomicAdd(&f.counts->paths, static_cast<unsigned long long>(taps));
    f.film[i] = sum / float(taps);
}

}  // namespace

void render_fast(FrameData f, const RenderConfig& c, const Geometry& geometry, Workspace& workspace,
                 Fast& fast, Timer& timer, RenderStats& stats) {
    const u32 n = c.width * c.height, grid = blocks(n);
    auto& now = fast.current;
    auto& old = fast.previous;
    Previous prev{};
    // Conservatively invalidate on any world edit. Camera-only changes use
    // world-space reprojection. Moving lights cannot share proposal support.
    if (c.continues && fast.state && fast.width == c.width && fast.height == c.height &&
        fast.bounces == c.max_bounces && fast.denoise == c.denoise && fast.restir == c.restir &&
        scene::same_world(*fast.state, *geometry.state)) {
        prev = {fast.camera, old.primary.get(), nullptr, old.color.get(), old.count.get(), old.extra.get()};
        if (c.restir && scene::same_light_samples(*fast.state, *geometry.state)) prev.reservoirs = old.reservoirs.get();
    }
    fast.state.reset();
    f.primary = now.primary.reserve(n);
    RenderConfig budget = c;
    if (c.denoise) {
        budget.spp = prev.primary ? std::min(c.spp + 8, kMaxFastSpp) : std::max(c.spp, c.hidden ? 4u : 64u);
        f.params.total_spp = budget.spp;
    }
    primary<<<grid, threads>>>(f, prev, c.spp, c.denoise);
    timer.mark(Primary);
    if (c.restir && f.params.light_count && c.max_bounces) {
        f.reservoirs = now.reservoirs.reserve(n);
        reservoirs<<<grid, threads>>>(f, prev);
        timer.mark(Resample);
    }
    trace_paths(f, budget, workspace, timer, stats);
    if (c.denoise) {
        Vec3* color = now.color.reserve(n);
        float* count = now.count.reserve(n);
        u32* extra = now.extra.reserve(n);
        temporal<<<grid, threads>>>(f, prev, color, count, extra);
        timer.mark(Temporal);
        if (!c.hidden) {
            Vec3* scratch = fast.scratch.reserve(n);
            atrous<<<grid, threads>>>(f, color, scratch, 1);
            atrous<<<grid, threads>>>(f, scratch, f.film, 2);
            atrous<<<grid, threads>>>(f, f.film, scratch, 4);
            timer.mark(Atrous);
            coverage<<<grid, threads>>>(f, scratch, geometry.motion);
            timer.mark(Coverage);
        }
    }
    std::swap(now, old);
    fast.camera = f.params.camera;
    fast.state = geometry.state;
    fast.width = c.width;
    fast.height = c.height;
    fast.bounces = c.max_bounces;
    fast.denoise = c.denoise;
    fast.restir = c.restir;
}

}  // namespace sora::hal::gpu
