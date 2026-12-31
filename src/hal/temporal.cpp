#include "hal/temporal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "hal/cpu_ref/parallel.hpp"
#include "hal/render_backend.hpp"

namespace sora::hal {

namespace {

float tune(const char* n, float d) { const char* v = std::getenv(n); return v ? std::strtof(v, nullptr) : d; }

Affine place_at(const scene::MotionTransform& m, float t) { return lerp(m.open, m.close, t); }

// An instance of this frame, and where it was in the last one.
struct Traveller {
    const scene::Mesh* mesh;
    const scene::Mesh* old_mesh;  // null if it was not there, or was made of other triangles
    Affine now, before;
    std::uint32_t slot;
    float memory;  // samples that its light may count for
    bool glossy;
};

Vec3 corner_mean(const std::vector<Vec3>& values, const std::vector<std::uint32_t>& indices, const HitItem& hit) {
    const std::uint32_t* i = &indices[std::size_t{hit.primitive} * 3];
    return values[i[0]] * (1.0f - hit.b1 - hit.b2) + values[i[1]] * hit.b1 + values[i[2]] * hit.b2;
}

Vec3 normal_at(const scene::Mesh& mesh, const Affine& m, const HitItem& hit) {
    if (!mesh.normals.empty()) {
        const Vec3 n = transform_normal(m, corner_mean(mesh.normals, mesh.indices, hit));
        if (dot(n, n) > 0.0f) return normalize(n);
    }
    const std::uint32_t* i = &mesh.indices[std::size_t{hit.primitive} * 3];
    const Vec3 a = transform_point(m, mesh.positions[i[0]]);
    const Vec3 n = cross(transform_point(m, mesh.positions[i[1]]) - a, transform_point(m, mesh.positions[i[2]]) - a);
    return dot(n, n) > 0.0f ? normalize(n) : vec3(0.0f, 0.0f, 1.0f);
}

std::uint32_t name_surface(Vec3 normal, Vec3 to_eye, std::uint32_t slot) {
    const bool front = dot(normal, to_eye) > 0.0f;
    return pack_surface(pack_normal(front ? normal : -normal), slot, front ? 0u : 1u);
}

}  // namespace

void TemporalHistory::forget() { state_ = nullptr; }

std::uint64_t TemporalHistory::bytes(std::uint64_t pixels) {
    return pixels * 2 * (sizeof(SeenSurface) + sizeof(GatheredLight));
}

void TemporalHistory::accumulate(const RenderConfig& config, const SeenFrame& seen, RenderOutput& out) {
    const std::uint32_t pixels = config.width * config.height;
    const float width = static_cast<float>(config.width), height = static_cast<float>(config.height);
    const int w = static_cast<int>(config.width), h = static_cast<int>(config.height);
    const scene::SceneState& state = *seen.state;
    const FrameParams frame = make_frame_params(config, state, 0);
    const View view{camera_at(frame.camera, scene::camera_motion(state.camera), seen.time), frame.optics};
    const bool known = config.continues && state_ && width_ == config.width && height_ == config.height;
    const float samples = static_cast<float>(config.spp);
    static const float kMemory = tune("T_MEM", 4.0f), kGamma = tune("T_GAMMA", 1.5f), kDev = tune("T_DEV", 1.0f),
                       kFiltered = tune("T_FILT", 32.0f), kTol = tune("T_TOL", 0.01f), kLin = tune("T_LIN", 1.0f), kGate = tune("T_GATE", 1.0f), kWide = tune("T_WIDE", 4.0f), kBlur = tune("T_BLUR", 3.0f), kAov = tune("T_AOV", 0.02f), kShift = tune("T_SHIFT", 0.25f), kGloss = tune("T_GLOSS", 0.4f);
    static const int kKernel = (int)tune("T_KERNEL", 2.0f);

    std::vector<Traveller> travellers;
    for (const scene::DrawInstance& in : scene::build_draw_list(state).instances) {
        const auto& slot = state.instances[in.slot];
        const auto& mesh = state.meshes[in.mesh];
        Traveller t{mesh.value->data.get(), nullptr, place_at(in.transform, seen.time), {}, in.slot, 0.0f, false};
        const Material& m = *state.materials[in.material].value;
        t.memory = kMemory * samples;
        t.glossy = m.transmission > 0.0f || m.roughness < kGloss || (m.clearcoat > 0.0f && m.clearcoat_roughness < kGloss);
        if (known && in.slot < state_->instances.size() && state_->instances[in.slot].generation == slot.generation &&
            state_->instances[in.slot].value && scene::is_drawn(*state_->instances[in.slot].value)) {
            const scene::Instance& old = *state_->instances[in.slot].value;
            const auto& old_mesh = state_->meshes[old.mesh.index];
            if (old.mesh == slot.value->mesh && old_mesh.value->topology_version == mesh.value->topology_version) {
                t.old_mesh = old_mesh.value->data.get();
                t.before = place_at(old.transform, time_);
            }
        }
        travellers.push_back(t);
    }

    next_seen_.resize(pixels);
    old_.resize(pixels);
    static std::vector<float> blur; static std::vector<SurfaceAov> aov, old_aov;
    blur.assign(pixels, 0.0f); old_aov.resize(pixels); if (aov.size() != pixels) aov.assign(pixels, no_aov());
    parallel_for(pixels, [&](std::uint32_t i) {
        const float x = static_cast<float>(i % config.width) + 0.5f, y = static_cast<float>(i / config.width) + 0.5f;
        const HitItem& hit = seen.hits[i];
        SeenSurface& now = next_seen_[i];
        GatheredLight& old = old_[i];
        old = {vec3(0.0f), 0.0f};
        Vec3 before;  // where it was
        std::uint32_t surface = kNoSurface;  // and what it was seen as
        float distance = 1.0f, memory = kMemory * samples;
        if (hit.instance == kNoHit) {
            const Vec3 direction = distorted_direction(view.camera, view.optics, x, y, width, height);
            now = {direction, kNoSurface};
            if (!known) return;
            before = view_.camera.position + direction;
        } else {
            const Traveller& t = travellers[hit.instance];
            const Vec3 position = transform_point(t.now, corner_mean(t.mesh->positions, t.mesh->indices, hit));
            now = {position, name_surface(normal_at(*t.mesh, t.now, hit), view.camera.position - position, t.slot)};
            if (!known || !t.old_mesh) return;
            before = transform_point(t.before, corner_mean(t.old_mesh->positions, t.old_mesh->indices, hit));
            surface = name_surface(normal_at(*t.old_mesh, t.before, hit), view_.camera.position - before, t.slot);
            distance = length(before - view_.camera.position);
            memory = t.memory;
            if (t.glossy) {
                const Vec3 eye = (view.camera.position - position) - (view_.camera.position - before);
                const float shift = length(eye) / distance * height / (2.0f * length(view.camera.up));
                memory *= f_clamp(2.0f - shift / kShift, 0.0f, 1.0f);
                if (!(memory > 0.0f)) return;
            }
        }
        const FilmPoint film = film_position(view_.camera, view_.optics, before, width, height);
        if (!(film.depth > 0.0f && film.x >= 0.0f && film.x < width && film.y >= 0.0f && film.y < height)) return;
        FilmCell cx = film_cell(film.x), cy = film_cell(film.y);
        const auto pixel_at = [&](int u, int v) { return static_cast<std::size_t>(v) * config.width + static_cast<std::size_t>(u); };
        const auto shows = [&](int u, int v) {
            return u >= 0 && v >= 0 && u < w && v < h && shows_surface(seen_[pixel_at(u, v)], before, surface, distance);
        };
        // The four pixels around the place.
        Vec3 sum = vec3(0.0f), low = vec3(1e30f), high = vec3(0.0f);
        float weight = 0.0f, count = 0.0f;
        SurfaceAov guide = no_aov();
        if (kKernel == 0) { cx.first = (int)std::floor(film.x); cy.first = (int)std::floor(film.y); cx.past = cy.past = 0.0f; }
        for (int k = 0; k < 4; ++k) {
            const int u = cx.first + (k & 1), v = cy.first + (k >> 1);
            const float share = ((k & 1) ? cx.past : 1.0f - cx.past) * ((k >> 1) ? cy.past : 1.0f - cy.past);
            if (!(share > 0.0f) || !shows(u, v)) continue;
            const GatheredLight& g = light_[pixel_at(u, v)];
            sum = sum + g.radiance * share;
            count += g.samples * share;
            weight += share;
            guide.albedo = guide.albedo + aov[pixel_at(u, v)].albedo * share;
            guide.normal = guide.normal + aov[pixel_at(u, v)].normal * share;
            low = vec3(f_min(low.x, g.radiance.x), f_min(low.y, g.radiance.y), f_min(low.z, g.radiance.z));
            high = vec3(f_max(high.x, g.radiance.x), f_max(high.y, g.radiance.y), f_max(high.z, g.radiance.z));
        }
        if (!(weight > 0.01f)) return;
        old = {sum / weight, f_min(count, memory)};  // the count of a part of them is a part of it
        old_aov[i] = {guide.albedo / weight, guide.normal / weight};
        if (weight < 0.999f || (cx.past == 0.0f && cy.past == 0.0f)) return;
        // Sharper, if all of the 16 show the surface, and never beyond the four.
        Vec3 sharp = vec3(0.0f);
        for (int k = 0; k < 16; ++k) {
            const int u = cx.first - 1 + (k & 3), v = cy.first - 1 + (k >> 2);
            const float share = catmull_rom(cx.past, k & 3) * catmull_rom(cy.past, k >> 2);
            if (share == 0.0f) continue;
            if (u < 0 || v < 0 || u >= w || v >= h) return;
            if (kKernel == 2 && !shows(u, v)) return;
            sharp = sharp + light_[pixel_at(u, v)].radiance * share;
        }
        blur[i] = luminance(sharp) - luminance(old.radiance);
        if (kKernel != 2) return;
        old.radiance = vec3(f_clamp(sharp.x, low.x, high.x), f_clamp(sharp.y, low.y, high.y), f_clamp(sharp.z, low.z, high.z));
    });

    light_.resize(pixels);
    const float exposure = frame.exposure_scale;
    parallel_for(pixels, [&](std::uint32_t i) {
        const Vec3 now = out.linear[i];
        GatheredLight old = old_[i];
        if (!(old.samples > 0.0f)) {
            light_[i] = {now, samples};
            aov[i] = {out.albedo[i], out.normal[i]};
            return;
        }
        const int x = static_cast<int>(i % config.width), y = static_cast<int>(i / config.width);
        RegionLight r = no_region();
        float level = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (int v = std::max(y - kRegionRadius, 0); v <= std::min(y + kRegionRadius, h - 1); ++v)
            for (int u = std::max(x - kRegionRadius, 0); u <= std::min(x + kRegionRadius, w - 1); ++u) {
                const std::size_t j = static_cast<std::size_t>(v) * config.width + static_cast<std::size_t>(u);
                if (!same_instance(next_seen_[j].surface, next_seen_[i].surface) || !(old_[j].samples > 0.0f)) continue;
                const float a = luminance(out.linear[j]), b = luminance(old_[j].radiance);
                level += b; d1 += a - b; d2 += (a - b) * (a - b);
                r = add_pixel(r, to_range(out.linear[j], exposure), to_range(old_[j].radiance, exposure));
            }
        const Vec3 mean = r.sum / r.count, spread2 = r.squares / r.count - mean * mean;
        float change = r.change / r.count, noise = f_max(r.change2 / r.count - change * change, 0.0f);
        if (kLin > 0.0f) {
            const float scale = 1.0f / (level / r.count + 0.02f / exposure);
            change = d1 / r.count * scale;
            noise = f_max(d2 / r.count * scale * scale - change * change, 0.0f);
        }
        const float beyond = change * change - kDev * kDev * noise / r.count - kTol * kTol;
        if (beyond > 0.0f) old.samples = f_min(old.samples, samples * noise / (kFiltered * beyond));
        if (kBlur > 0.0f) {  // what interpolation takes away may not be worse than the noise that it saves
            const float scale = 1.0f / (level / r.count + 0.02f / exposure), e = blur[i] * scale * kBlur;
            const float e2 = e * e - 1e-6f;
            if (e2 > 0.0f) old.samples = f_min(old.samples, samples * noise / e2);
        }
        if (kAov > 0.0f) {
            const Vec3 a = out.albedo[i] - old_aov[i].albedo, b = out.normal[i] - old_aov[i].normal;
            const float d = f_sqrt(f_max(dot(a, a), 0.25f * dot(b, b)));
            old.samples *= f_clamp(2.0f - d / kAov, 0.0f, 1.0f);
        }
        if (kGamma > 0.0f) {
            const Vec3 half = vec3(f_sqrt(f_max(spread2.x, 0.0f)), f_sqrt(f_max(spread2.y, 0.0f)), f_sqrt(f_max(spread2.z, 0.0f))) * (kGate > 0.0f && !(beyond > 0.0f) ? kWide : kGamma);
            const Vec3 c = to_range(old.radiance, exposure), lo = mean - half, hi = mean + half;
            const Vec3 kept = vec3(f_clamp(c.x, f_max(lo.x, 0.0f), hi.x), f_clamp(c.y, f_max(lo.y, 0.0f), hi.y), f_clamp(c.z, f_max(lo.z, 0.0f), hi.z));
            if (!(kept == c)) old.radiance = from_range(kept, exposure);
        }
        const float total = old.samples + samples;
        light_[i] = {lerp(now, old.radiance, old.samples / total), total};
        aov[i] = {lerp(out.albedo[i], old_aov[i].albedo, old.samples / total), lerp(out.normal[i], old_aov[i].normal, old.samples / total)};
    });
    static const bool kGiveAov = tune("T_GIVE", 1.0f) > 0.0f;
    parallel_for(pixels, [&](std::uint32_t i) { out.linear[i] = light_[i].radiance; if (kGiveAov) out.albedo[i] = aov[i].albedo, out.normal[i] = aov[i].normal; });
    if (std::getenv("T_SHOW")) for (std::uint32_t i = 0; i < pixels; ++i) out.linear[i] = vec3(light_[i].samples / samples, old_[i].samples / samples, 0.0f);

    seen_.swap(next_seen_);
    state_ = seen.state;
    time_ = seen.time;
    view_ = view;
    width_ = config.width;
    height_ = config.height;
}

}  // namespace sora::hal
