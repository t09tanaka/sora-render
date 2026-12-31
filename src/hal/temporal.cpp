#include "hal/temporal.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "hal/cpu_ref/parallel.hpp"
#include "hal/render_backend.hpp"
#include "sora/shared/texture.h"

namespace sora::hal {

namespace {

Affine place_at(const scene::MotionTransform& m, float t) { return lerp(m.open, m.close, t); }

// An instance of this frame, and where it was in the last one.
struct Traveller {
    const scene::Mesh* mesh;
    const scene::Mesh* old_mesh;  // null if it was not there, or was made of other triangles
    Affine now, before;
    std::uint32_t slot;
    scene::MaterialDesc material;
    const scene::TextureDesc* roughness;  // or null
};

std::vector<Traveller> travellers(const SeenFrame& seen, const scene::SceneState* last, float last_time) {
    const scene::SceneState& state = *seen.state;
    std::vector<Traveller> list;
    for (const scene::DrawInstance& in : scene::build_draw_list(state).instances) {
        const auto& slot = state.instances[in.slot];
        const scene::MeshState& mesh = *state.meshes[in.mesh].value;
        const scene::MaterialDesc& material = *state.materials[in.material].value;
        Traveller t{mesh.data.get(), nullptr, place_at(in.transform, seen.time), {}, in.slot, material,
                    material.roughness_tex == kNoTexture ? nullptr : state.textures[material.roughness_tex].value->data.get()};
        if (last && in.slot < last->instances.size() && last->instances[in.slot].generation == slot.generation &&
            last->instances[in.slot].value && scene::is_drawn(*last->instances[in.slot].value)) {
            const scene::Instance& old = *last->instances[in.slot].value;
            const auto& old_mesh = last->meshes[old.mesh.index].value;
            if (old.mesh == slot.value->mesh && old_mesh->topology_version == mesh.topology_version) {
                t.old_mesh = old_mesh->data.get();
                t.before = place_at(old.transform, last_time);
            }
        }
        list.push_back(t);
    }
    return list;
}

template <class T>
T at_hit(const std::vector<T>& values, const std::vector<std::uint32_t>& indices, const HitItem& hit) {
    const std::uint32_t* i = &indices[std::size_t{hit.primitive} * 3];
    return values[i[0]] * (1.0f - hit.b1 - hit.b2) + values[i[1]] * hit.b1 + values[i[2]] * hit.b2;
}

// The green channel of the nearest texel, which tells well enough whether something is wet or dry.
float roughness_at(const scene::TextureDesc& texture, Vec2 uv) {
    const auto index = [](float x, std::uint32_t n) {
        return std::min(static_cast<std::uint32_t>((x - std::floor(x)) * static_cast<float>(n)), n - 1);
    };
    const std::size_t i = (std::size_t{index(uv.y, texture.height)} * texture.width + index(uv.x, texture.width)) * 4 + 1;
    if (!texture.linear.empty()) return texture.linear[i];
    if (!texture.srgb8.empty()) return srgb_to_linear(static_cast<float>(texture.srgb8[i]) / 255.0f);
    return static_cast<float>(texture.unorm8[i]) / 255.0f;
}

bool glossy_at(const Traveller& t, const HitItem& hit) {
    if (!t.roughness) return is_glossy(t.material);
    scene::MaterialDesc m = t.material;
    m.roughness *= roughness_at(*t.roughness, t.mesh->uvs.empty() ? Vec2{0.0f, 0.0f} : at_hit(t.mesh->uvs, t.mesh->indices, hit));
    return is_glossy(m);
}

Vec3 normal_at(const scene::Mesh& mesh, const Affine& m, const HitItem& hit) {
    Vec3 n = mesh.normals.empty() ? vec3(0.0f) : transform_normal(m, at_hit(mesh.normals, mesh.indices, hit));
    if (!(dot(n, n) > 0.0f)) {
        const std::uint32_t* i = &mesh.indices[std::size_t{hit.primitive} * 3];
        const Vec3 a = transform_point(m, mesh.positions[i[0]]);
        n = cross(transform_point(m, mesh.positions[i[1]]) - a, transform_point(m, mesh.positions[i[2]]) - a);
    }
    return dot(n, n) > 0.0f ? normalize(n) : vec3(0.0f, 0.0f, 1.0f);
}

// What of an instance was hit, as it was with this mesh at this place.
SeenSurface surface_at(const scene::Mesh& mesh, const Affine& m, const HitItem& hit, std::uint32_t slot, Vec3 eye) {
    const Vec3 position = transform_point(m, at_hit(mesh.positions, mesh.indices, hit)), normal = normal_at(mesh, m, hit);
    const bool front = dot(normal, eye - position) > 0.0f;
    return {position, pack_surface(pack_normal(front ? normal : -normal), slot, front ? 0u : 1u)};
}

SurfaceAov operator*(const SurfaceAov& a, float s) { return {a.albedo * s, a.normal * s}; }
SurfaceAov operator+(const SurfaceAov& a, const SurfaceAov& b) { return {a.albedo + b.albedo, a.normal + b.normal}; }

}  // namespace

std::uint64_t TemporalHistory::bytes(std::uint64_t pixels) {
    return pixels * 2 * (sizeof(SeenSurface) + sizeof(GatheredLight) + sizeof(GatheredGuides));
}

// Fills in old_light_ and old_guides_ for the pixels of the new frame, with no samples where there is nothing to reuse.
void TemporalHistory::reproject(const SeenFrame& seen, const View& view, float samples, float exposure) {
    const float width = static_cast<float>(width_), height = static_cast<float>(height_);
    const int w = static_cast<int>(width_), h = static_cast<int>(height_);
    const auto pixel_at = [&](int x, int y) { return static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x); };
    const std::vector<Traveller> list = travellers(seen, state_.get(), time_);
    parallel_for(width_ * height_, [&](std::uint32_t i) {
        const HitItem& hit = seen.hits[i];
        next_seen_[i] = hit.instance == kNoHit
                            ? SeenSurface{distorted_direction(view.camera, view.optics, static_cast<float>(i % width_) + 0.5f,
                                                              static_cast<float>(i / width_) + 0.5f, width, height),
                                          kNoSurface}
                            : surface_at(*list[hit.instance].mesh, list[hit.instance].now, hit, list[hit.instance].slot,
                                         view.camera.position);
    });
    parallel_for(width_ * height_, [&](std::uint32_t i) {
        old_light_[i] = {vec3(0.0f), 0.0f};
        old_guides_[i] = {no_aov(), 0.0f};
        if (!state_) return;
        const SeenSurface& now = next_seen_[i];
        const HitItem& hit = seen.hits[i];
        const Vec3 last_eye = view_.camera.position;
        SeenSurface before{last_eye + now.position, kNoSurface};  // of the sky
        float distance = 1.0f, memory = 1.0f;
        if (hit.instance != kNoHit) {
            const Traveller& t = list[hit.instance];
            if (!t.old_mesh) return;
            before = surface_at(*t.old_mesh, t.before, hit, t.slot, last_eye);
            distance = length(before.position - last_eye);
            if (glossy_at(t, hit)) {
                const Vec3 shift = (view.camera.position - now.position) - (last_eye - before.position);
                // A mirror that turns turns the image in it by twice the angle.
                const float turn = 2.0f * length(surface_normal(now.surface) - surface_normal(before.surface));
                memory = glossy_memory((length(shift) / distance + turn) * height / (2.0f * length(view.camera.up)));
            }
        }
        const FilmPoint film = film_position(view_.camera, view_.optics, before.position, width, height);
        if (!(film.depth > 0.0f && film.x >= 0.0f && film.x < width && film.y >= 0.0f && film.y < height)) return;
        const FilmCell cx = film_cell(film.x), cy = film_cell(film.y);
        const auto shows = [&](int x, int y) {
            return x >= 0 && y >= 0 && x < w && y < h &&
                   shows_surface(seen_[pixel_at(x, y)], before.position, before.surface, distance);
        };
        // A mean of the four pixels around the place, or of those that show the surface.
        const bool between = cx.past != 0.0f || cy.past != 0.0f;
        Vec3 sum = vec3(0.0f), low = vec3(1e30f), high = vec3(0.0f);
        SurfaceAov aov = no_aov();
        float weight = 0.0f, light_samples = 0.0f, guide_samples = 0.0f;
        float brightest = 0.0f, luminances = 0.0f, shown = 0.0f, nearest_share = 0.0f;
        Vec3 nearest = vec3(0.0f);
        for (int k = 0; k < 4; ++k) {
            const int x = cx.first + (k & 1), y = cy.first + (k >> 1);
            const float share = ((k & 1) != 0 ? cx.past : 1.0f - cx.past) * ((k >> 1) != 0 ? cy.past : 1.0f - cy.past);
            if (!(share > 0.0f) || !shows(x, y)) continue;
            const GatheredLight& light = light_[pixel_at(x, y)];
            const GatheredGuides& guides = guides_[pixel_at(x, y)];
            const Vec3 c = light.radiance;
            weight += share;
            sum = sum + c * share;
            brightest = f_max(brightest, luminance(c));
            luminances += luminance(c);
            shown += 1.0f;
            if (share > nearest_share) nearest_share = share, nearest = c;
            aov = aov + guides.aov * share;
            light_samples += light.samples * share;
            guide_samples += guides.samples * share;
            low = vec3(f_min(low.x, c.x), f_min(low.y, c.y), f_min(low.z, c.z));
            high = vec3(f_max(high.x, c.x), f_max(high.y, c.y), f_max(high.z, c.z));
        }
        if (!(weight > 0.01f)) return;
        const float most = kReusedFrames * samples, kept = between ? kResampled : 1.0f;
        old_guides_[i] = {aov * (1.0f / weight), f_min(guide_samples, most) * kept};
        if (between) {
            // The middle of a pixel does not tell how much of it an outline covers, and that has changed.
            const int x = static_cast<int>(i % width_), y = static_cast<int>(i / width_);
            for (int v = std::max(y - 1, 0); v <= std::min(y + 1, h - 1); ++v)
                for (int u = std::max(x - 1, 0); u <= std::min(x + 1, w - 1); ++u)
                    if (!same_thing(next_seen_[pixel_at(u, v)].surface, now.surface)) return;
        }
        old_light_[i] = {sum / weight, f_min(light_samples, most * memory) * kept};
        if (!between) return;
        if (is_lone_dot(brightest, luminances, shown, exposure)) {
            old_light_[i].radiance = nearest;
            return;
        }
        if (weight < 0.999f) return;
        // Sharper, if all of the sixteen show the surface, but never beyond the four.
        Vec3 sharp = vec3(0.0f);
        for (int k = 0; k < 16; ++k) {
            const int x = cx.first - 1 + (k & 3), y = cy.first - 1 + (k >> 2);
            const float share = catmull_rom(cx.past, k & 3) * catmull_rom(cy.past, k >> 2);
            if (share == 0.0f) continue;
            if (!shows(x, y)) return;
            sharp = sharp + light_[pixel_at(x, y)].radiance * share;
        }
        old_light_[i].radiance =
            vec3(f_clamp(sharp.x, low.x, high.x), f_clamp(sharp.y, low.y, high.y), f_clamp(sharp.z, low.z, high.z));
    });
}

void TemporalHistory::accumulate(const RenderConfig& config, const SeenFrame& seen, RenderOutput& out) {
    const std::size_t pixels = std::size_t{config.width} * config.height;
    if (!config.continues || width_ != config.width || height_ != config.height) forget();
    width_ = config.width;
    height_ = config.height;
    for (auto* surfaces : {&seen_, &next_seen_}) surfaces->resize(pixels);
    for (auto* light : {&light_, &old_light_}) light->resize(pixels);
    for (auto* guides : {&guides_, &old_guides_}) guides->resize(pixels);

    const FrameParams frame = make_frame_params(config, *seen.state, 0);
    const View view{camera_at(frame.camera, scene::camera_motion(seen.state->camera), seen.time), frame.optics};
    const float samples = static_cast<float>(config.spp), exposure = frame.exposure_scale;
    reproject(seen, view, samples, exposure);

    const int w = static_cast<int>(width_), h = static_cast<int>(height_);
    parallel_for(static_cast<std::uint32_t>(pixels), [&](std::uint32_t i) {
        const Vec3 now = out.linear[i];
        const SurfaceAov aov{out.albedo[i], out.normal[i]};
        GatheredLight old = old_light_[i];
        const GatheredGuides& guides = old_guides_[i];
        const float same = guides.samples > 0.0f ? same_guides(aov, guides.aov) : 0.0f;
        const float known = guides.samples * same, all_guides = known + samples;
        guides_[i] = {aov * (samples / all_guides) + guides.aov * (known / all_guides), all_guides};
        light_[i] = {now, samples};
        if (!(old.samples * same > 0.0f)) return;

        const int x = static_cast<int>(i % width_), y = static_cast<int>(i / width_);
        const auto each_around = [&](const auto& use) {  // of the same surface, with old light
            for (int v = std::max(y - kRegionRadius, 0); v <= std::min(y + kRegionRadius, h - 1); ++v)
                for (int u = std::max(x - kRegionRadius, 0); u <= std::min(x + kRegionRadius, w - 1); ++u) {
                    const std::size_t j = static_cast<std::size_t>(v) * width_ + static_cast<std::size_t>(u);
                    if (old_light_[j].samples > 0.0f && same_thing(next_seen_[j].surface, next_seen_[i].surface)) use(j, u - x, v - y);
                }
        };
        RegionLight region = no_region();
        each_around([&](std::size_t j, int dx, int dy) {
            const float before = luminance(old_light_[j].radiance);
            region = add_pixel(region, dx, dy, before, luminance(out.linear[j]) - before);
        });
        const float limit = samples_after_change(region, samples, exposure);
        if (limit < old.samples) {
            RegionRange range = no_range();
            each_around([&](std::size_t j, int, int) { range = add_light(range, out.linear[j], exposure); });
            old.radiance = lerp(clamp_to_region(range, old.radiance, exposure), old.radiance, limit / old.samples);
        }
        old.samples = f_min(old.samples, limit) * same;
        const float total = old.samples + samples;
        light_[i] = {lerp(now, old.radiance, old.samples / total), total};
    });
    parallel_for(static_cast<std::uint32_t>(pixels), [&](std::uint32_t i) {
        out.linear[i] = light_[i].radiance;
        out.albedo[i] = guides_[i].aov.albedo;
        out.normal[i] = guides_[i].aov.normal;
    });

    seen_.swap(next_seen_);
    state_ = seen.state;
    time_ = seen.time;
    view_ = view;
}

}  // namespace sora::hal
