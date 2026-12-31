// Layer A: the wavefront pipeline on the CPU, built from the same shared numeric headers as the
// GPU kernels. It exists to expose porting and ABI mistakes, not to be fast. Stage structure and
// queue records mirror src/hal/metal/wavefront.metal; ray traversal is this file's own.
#include <atomic>
#include <chrono>
#include <cstring>

#include "core/asset_cache.hpp"
#include "core/baked_texture.hpp"
#include "core/light_tree.hpp"
#include "core/manifold.hpp"
#include "hal/cpu_ref/bvh.hpp"
#include "hal/cpu_ref/parallel.hpp"
#include "hal/render_backend.hpp"
#include "sora/shared/restir.h"
#include "sora/shared/tonemap.h"

namespace sora::hal {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Fixed-capacity append queue; the atomic counter plays the role of the GPU's.
template <class T>
struct Queue {
    std::vector<T> items;
    std::atomic<std::uint32_t> count{0};
    void push(const T& item) { items[count.fetch_add(1, std::memory_order_relaxed)] = item; }
};

struct CpuMesh {
    std::uint64_t topology_version = 0, points_version = 0;
    std::vector<Vec3> positions, normals;
    std::vector<Vec2> uvs;
    std::vector<std::uint32_t> indices;
    Bvh blas;
};

// The smaller versions included, as the templates of sora/shared/texture.h take it.
struct CpuImage {
    const scene::BakedTexture* baked;
    std::uint32_t width, height, levels;

    Texel texel(std::uint32_t level, std::uint32_t x, std::uint32_t y) const {
        const std::uint32_t channels = scene::channels_of(baked->format), size = scene::bytes_per_texel(baked->format) / channels;
        const std::uint8_t* p =
            &baked->levels[level][(std::size_t{y} * level_side(width, level) + x) * channels * size];
        float v[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        for (std::uint32_t k = 0; k < channels; ++k, p += size) {
            std::uint16_t half;
            if (size == 1) v[k] = static_cast<float>(*p) / 255.0f;
            else if (size == 4) std::memcpy(&v[k], p, 4);
            else std::memcpy(&half, p, 2), v[k] = static_cast<float>(half) / 65535.0f;
        }
        if (baked->use == scene::TextureUse::Normal) return direction_texel(v[0], v[1]);
        if (baked->srgb) return {{srgb_to_linear(v[0]), srgb_to_linear(v[1]), srgb_to_linear(v[2])}, v[3]};
        return {{v[0], v[1], v[2]}, v[3]};
    }
    float spread(std::uint32_t level, std::uint32_t x, std::uint32_t y) const {
        return static_cast<float>(baked->spread[level - 1][std::size_t{y} * level_side(width, level) + x]) / 255.0f;
    }
};
struct CpuTexture {
    scene::TextureView source;
    std::shared_ptr<const scene::BakedTexture> baked;  // or null
};

struct Triangle {
    Vec3 v0, v1, v2;
};

// Moeller-Trumbore, two-sided.
bool intersect(const Triangle& tri, Vec3 o, Vec3 d, float& t_max, float& b1, float& b2) {
    const Vec3 e1 = tri.v1 - tri.v0, e2 = tri.v2 - tri.v0;
    const Vec3 p = cross(d, e2);
    const float det = dot(e1, p);
    if (det == 0.0f) return false;
    const float inv = 1.0f / det;
    const Vec3 s = o - tri.v0;
    const float u = dot(s, p) * inv;
    const Vec3 q = cross(s, e1);
    const float v = dot(d, q) * inv;
    const float t = dot(e2, q) * inv;
    if (!(u >= 0.0f && v >= 0.0f && u + v <= 1.0f && t > 0.0f && t < t_max)) return false;
    t_max = t;
    b1 = u;
    b2 = v;
    return true;
}

class CpuBackend final : public RenderBackend {
public:
    const char* name() const override { return "cpu"; }

    UploadStats upload_snapshot(const scene::Snapshot& snapshot) override {
        const auto start = Clock::now();
        UploadStats stats;
        if (scene::only_view_changed(state_, snapshot)) {
            state_ = snapshot.state;  // render() reads the camera and environment from here
            stats.build_ms = ms_since(start);
            return stats;
        }
        const scene::SceneState& state = *snapshot.state;
        meshes_.resize(state.meshes.size());
        for (std::size_t i = 0; i < meshes_.size(); ++i) sync_mesh(state.meshes[i], meshes_[i], stats);

        scene::TextureViews views = scene::texture_views(state);
        materials_ = std::move(views.materials);
        std::vector<CpuTexture> textures;
        for (const scene::TextureView& view : views.list) {
            const auto old = std::find_if(textures_.begin(), textures_.end(), [&](const CpuTexture& t) { return t.source == view; });
            CpuTexture& t = textures.emplace_back(view, old != textures_.end() ? old->baked : nullptr);
            if (!view.image || t.baked) continue;
            t.baked = scene::cached_bake(view);
            stats.texture_bytes += t.baked->bytes();
        }
        textures_ = std::move(textures);
        scene::DrawList list = scene::build_draw_list(state);
        if (state.environment_map != sky_source_) {
            sky_table_ = state.environment_map ? scene::build_sky_table(*state.environment_map) : scene::SkyTable{};
            sky_source_ = state.environment_map;
        }
        sky_ = scene::build_sky_lights(state, list, sky_table_);
        profiles_ = scene::build_emission_profiles(state);
        mirrors_ = {};
        mirrors_built_ = false;
        light_tree_ = {};
        instances_ = std::move(list.instances);
        lights_ = std::move(list.lights);

        std::vector<Aabb> bounds;
        for (const auto& in : instances_) {
            // Linear vertex motion stays inside the union of the two key poses.
            Aabb box;
            for (Vec3 p : meshes_[in.mesh].positions) {
                box.add(transform_point(in.transform.open, p));
                box.add(transform_point(in.transform.close, p));
            }
            bounds.push_back(box);
        }
        tlas_.build(bounds);
        stats.tlas_builds = 1;
        state_ = snapshot.state;
        stats.build_ms = ms_since(start);
        return stats;
    }

    void render(const RenderConfig& config, RenderOutput& out) override {
        validate(config);
        if (config.mode == RenderMode::kFast) throw std::invalid_argument("the cpu backend has no fast mode");
        if (!state_) throw std::logic_error("render() called before upload_snapshot()");
        const auto start = Clock::now();
        frame_ = make_frame_params(config, *state_, static_cast<std::uint32_t>(lights_.size()));
        camera_motion_ = scene::camera_motion(state_->camera);
        features_ = scene::features(*state_);
        if (config.manifold_nee && !mirrors_built_) {
            mirrors_ = scene::build_mirrors(*state_, scene::build_draw_list(*state_), sky_);
            mirrors_built_ = true;
        }
        if (config.manifold_nee && mirrors_.lights.node_count > 0) features_ |= kFeatureMirrors;
        if (config.light_tree && scene::wants_light_tree(lights_.size())) {
            if (light_tree_.nodes.empty())
                light_tree_ = scene::build_light_tree(scene::light_bounds(*state_, scene::build_draw_list(*state_)));
            features_ |= kFeatureLightTree;
        }
        verify_ = config.verify;
        fog_ = state_->fog;
        out.stats = {};
        out.stats.stage_ms.emplace();
        out.width = config.width;
        out.height = config.height;
        out.linear.assign(std::size_t{config.width} * config.height, vec3(0.0f));

        const auto waves = plan_waves(config);
        allocate(waves.front().pixel_count * waves.front().sample_count);
        aov_.resize(config.aov ? time_.size() : 0);
        aov_film_.assign(config.aov ? out.linear.size() : 0, no_aov());
        out.albedo = {};
        out.normal = {};
        const bool adaptive = samples_adaptively(config);
        const std::size_t pixel_count = out.linear.size();
        counts_.assign(adaptive ? pixel_count : 0, 0);
        listed_.assign(adaptive ? pixel_count : 0, 0);
        pilot_.assign(adaptive ? pixel_count : 0, 0.0f);
        const auto run = [&](const std::vector<WaveParams>& some) {
            for (const WaveParams& w : some) run_wave(w, out);
            out.stats.waves += static_cast<std::uint32_t>(some.size());
            out.stats.samples += path_count(some);
        };
        extra_ = false;
        run(adaptive ? plan_pilot(config) : waves);
        if (adaptive) {
            const auto more = plan_extra_samples(config, pilot_, counts_, listed_, static_cast<std::uint32_t>(time_.size()));
            extra_ = true;
            run(more);
        }
        const auto samples_of = [&](std::uint32_t i) { return static_cast<float>(adaptive ? counts_[i] : config.spp); };

        const auto tone = Clock::now();
        const std::uint32_t pixels = static_cast<std::uint32_t>(out.linear.size());
        parallel_for(pixels, [&](std::uint32_t i) { out.linear[i] = out.linear[i] / samples_of(i); });
        if (config.aov) {
            out.albedo.resize(pixels);
            out.normal.resize(pixels);
            parallel_for(pixels, [&](std::uint32_t i) {
                out.albedo[i] = aov_film_[i].albedo / samples_of(i);
                out.normal[i] = aov_film_[i].normal / samples_of(i);
            });
        }
        develop(config, frame_.camera, out);
        out.stats.stage_ms->tonemap = out.stats.post_ms = ms_since(tone);
        out.stats.trace_ms = ms_since(start) - out.stats.post_ms;
        out.stats.nan_count = nan_count_.exchange(0);
        out.stats.inf_count = inf_count_.exchange(0);
        out.stats.time_mismatch_count = time_mismatch_.exchange(0);
        out.stats.light_mismatch_count = light_mismatch_.exchange(0);
        out.stats.render_ms = ms_since(start);
    }

    std::span<const HitItem> seen_surfaces(const RenderConfig& config, float shutter_t) override {
        validate(config);
        if (!state_) throw std::logic_error("seen_surfaces() called before upload_snapshot()");
        frame_ = make_frame_params(config, *state_, static_cast<std::uint32_t>(lights_.size()));
        frame_.seed = 0;  // surfaces with holes are there or not for all frames alike
        features_ = scene::features(*state_);
        const CameraBasis camera = camera_at(frame_.camera, scene::camera_motion(state_->camera), shutter_t);
        seen_.resize(std::size_t{config.width} * config.height);
        parallel_for(static_cast<std::uint32_t>(seen_.size()), [&](std::uint32_t i) {
            const Vec3 direction = distorted_direction(
                camera, frame_.optics, static_cast<float>(i % config.width) + 0.5f, static_cast<float>(i / config.width) + 0.5f,
                static_cast<float>(config.width), static_cast<float>(config.height));
            seen_[i] = closest(camera.position, direction, 1e30f, shutter_t, false, {0, 0, 0}, 0.0f, true);
        });
        return seen_;
    }

private:
    static void sync_mesh(const scene::Slot<scene::MeshState>& slot, CpuMesh& dst, UploadStats& stats) {
        if (!slot.value) {
            dst = {};
            return;
        }
        const scene::MeshState& src = *slot.value;
        const bool known = dst.topology_version != 0;
        const bool new_topology = dst.topology_version != src.topology_version;
        if (!new_topology && dst.points_version == src.points_version) return;

        dst.positions = src.data->positions;
        dst.normals = src.data->normals;
        (known ? stats.vertex_reupload_bytes : stats.vertex_upload_bytes) +=
            (dst.positions.size() + dst.normals.size()) * sizeof(Vec3);
        if (new_topology) {
            dst.uvs = src.data->uvs;
            stats.vertex_upload_bytes += dst.uvs.size() * sizeof(Vec2);
            dst.indices = src.data->indices;
            stats.index_bytes += dst.indices.size() * sizeof(std::uint32_t);
        }
        std::vector<Aabb> boxes(dst.indices.size() / 3);
        for (std::size_t p = 0; p < boxes.size(); ++p)
            for (int k = 0; k < 3; ++k) boxes[p].add(dst.positions[dst.indices[p * 3 + k]]);
        dst.blas.build(boxes);
        ++stats.blas_builds;
        dst.topology_version = src.topology_version;
        dst.points_version = src.points_version;
    }

    void allocate(std::uint32_t capacity) {
        pixel_.resize(capacity);
        time_.resize(capacity);
        throughput_.resize(capacity);
        radiance_.resize(capacity);
        bsdf_pdf_.resize(capacity);
        light_vertices_.resize(capacity);
        medium_.resize(capacity);
        straight_.resize(capacity);
        cones_.resize(capacity);
        hits_.resize(capacity);
        rays_[0].items.resize(capacity);
        rays_[1].items.resize(capacity);
        shadows_.items.resize(capacity);
        mirror_paths_.resize(has(kFeatureMirrors) ? capacity : 0);
        mirror_jobs_.items.resize(has(kFeatureMirrors) ? capacity : 0);
    }

    void run_wave(const WaveParams& w, RenderOutput& out) {
        const std::uint32_t paths = w.pixel_count * w.sample_count;
        StageTimes& ms = *out.stats.stage_ms;
        auto timed = [](double& slot, std::uint32_t count, auto&& kernel) {
            const auto start = Clock::now();
            parallel_for(count, kernel);
            slot += ms_since(start);
        };
        rays_[0].count = paths;
        timed(ms.raygen, paths, [&](std::uint32_t i) { raygen(w, i); });
        for (std::uint32_t depth = 0; depth <= frame_.max_bounces; ++depth) {
            Queue<RayItem>& in = rays_[depth & 1];
            Queue<RayItem>& next = rays_[(depth + 1) & 1];
            const std::uint32_t count = in.count;
            if (count == 0) break;
            next.count = 0;
            shadows_.count = 0;
            mirror_jobs_.count = 0;
            out.stats.path_rays += count;
            timed(ms.trace, count, [&](std::uint32_t i) { trace(w, depth, in.items[i], hits_[i]); });
            if (has(kFeatureFog)) {
                extra_shadow_rays_ = 0;
                timed(ms.medium, count, [&](std::uint32_t i) { medium(w, depth, in.items[i], hits_[i]); });
                out.stats.shadow_rays += extra_shadow_rays_;
            }
            timed(ms.shade, count, [&](std::uint32_t i) { shade(w, depth, in.items[i], hits_[i], next); });
            out.stats.shadow_rays += shadows_.count;
            timed(ms.shadow, shadows_.count, [&](std::uint32_t i) { shadow(w, depth, shadows_.items[i]); });
            if (mirror_jobs_.count == 0) continue;
            extra_shadow_rays_ = 0;
            timed(ms.shadow, mirror_jobs_.count, [&](std::uint32_t i) { mirror(w, depth, mirror_jobs_.items[i]); });
            out.stats.shadow_rays += extra_shadow_rays_;
        }
        timed(ms.accumulate, w.pixel_count, [&](std::uint32_t i) { accumulate(w, i, out.linear); });
        if (!pilot_.empty() && !extra_) timed(ms.accumulate, w.pixel_count, [&](std::uint32_t i) { measure_pilot(w, i); });
        if (!aov_.empty()) timed(ms.accumulate, w.pixel_count, [&](std::uint32_t i) { accumulate_aov(w, i); });
    }

    bool has(std::uint32_t feature) const { return (features_ & feature) != 0; }

    // Pixel `n` of a wave: from the list for the extra samples of adaptive sampling.
    std::uint32_t nth_pixel(const WaveParams& w, std::uint32_t n) const {
        return extra_ ? listed_[w.first_pixel + n] : w.first_pixel + n;
    }

    Sample2 random(const WaveParams& w, std::uint32_t path, std::uint32_t dimension) const {
        return sample_2d_pixel(frame_.sampler, frame_.seed, pixel_[path], frame_.width, wave_sample(w, path), dimension);
    }

    void raygen(const WaveParams& w, std::uint32_t path) {
        const std::uint32_t pixel = pixel_[path] = nth_pixel(w, path / w.sample_count);
        const Sample2 film = random(w, path, kDimFilm);
        const float x = static_cast<float>(pixel % frame_.width) + film.x;
        const float y = static_cast<float>(pixel / frame_.width) + film.y;
        time_[path] = random(w, path, kDimTime).x;
        throughput_[path] = vec3(1.0f);
        radiance_[path] = vec3(0.0f);
        bsdf_pdf_[path] = 0.0f;
        medium_[path] = kNoMedium;
        straight_[path] = kNoStraightWay;
        if (has(kFeatureMirrors)) mirror_paths_[path] = {vec3(0.0f), 0u};
        CameraBasis camera = frame_.camera;
        Lens lens = frame_.lens;
        if (has(kFeatureCameraMotion)) {
            camera = camera_at(camera, camera_motion_, time_[path]);
            lens = lens_at(lens, camera_motion_, time_[path]);
        }
        Vec3 origin = camera.position;
        Vec3 direction = distorted_direction(camera, frame_.optics, x, y, static_cast<float>(frame_.width),
                                             static_cast<float>(frame_.height));
        cones_[path] = {0.0f, frame_.cone_scale * pixel_spread(camera, direction, frame_.height)};
        if (lens.radius > 0.0f) {
            const LensRay through = thin_lens_ray(camera, lens, frame_.optics, direction, random(w, path, kDimLens));
            origin = through.origin;
            direction = through.direction;
        }
        rays_[0].items[path] = {origin, 1e30f, direction, path};
    }

    CpuImage image(std::uint32_t index) const {
        const scene::BakedTexture& t = *textures_[index].baked;
        return {&t, t.width, t.height, static_cast<std::uint32_t>(t.levels.size())};
    }
    // The image itself, at a point.
    Texel sample_texture(std::uint32_t index, Vec2 uv, bool clamp_rows) const {
        return sample_level(image(index), 0u, uv, clamp_rows);
    }

    Vec2 surface_uv(const CpuMesh& mesh, std::uint32_t primitive, float b1, float b2) const {
        if (mesh.uvs.empty()) return vec2(0.0f, 0.0f);
        return mesh.uvs[mesh.indices[primitive * 3]] * (1.0f - b1 - b2) + mesh.uvs[mesh.indices[primitive * 3 + 1]] * b1 +
               mesh.uvs[mesh.indices[primitive * 3 + 2]] * b2;
    }

    static Tangents triangle_tangents(const CpuMesh& mesh, std::uint32_t primitive, const Triangle& t) {
        Vec2 a = vec2(0.0f, 0.0f), b = a;
        if (!mesh.uvs.empty()) {
            const Vec2 uv0 = mesh.uvs[mesh.indices[primitive * 3]];
            a = mesh.uvs[mesh.indices[primitive * 3 + 1]] + uv0 * -1.0f;
            b = mesh.uvs[mesh.indices[primitive * 3 + 2]] + uv0 * -1.0f;
        }
        return surface_tangents(t.v1 - t.v0, t.v2 - t.v0, a, b);
    }

    float surface_coverage(const Material& m, const CpuMesh& mesh, std::uint32_t primitive, float b1, float b2) const {
        const bool textured = m.base_color_tex != kNoTexture;
        return coverage(m, textured ? sample_texture(m.base_color_tex, surface_uv(mesh, primitive, b1, b2), false).alpha
                                    : 1.0f);
    }

    // How the texture coordinates of a triangle change along its edges in the world.
    static TriangleMap triangle_map(const CpuMesh& mesh, std::uint32_t primitive, const Triangle& t) {
        TriangleMap map{t.v1 - t.v0, t.v2 - t.v0, vec2(0.0f, 0.0f), vec2(0.0f, 0.0f)};
        if (!mesh.uvs.empty()) {
            const Vec2 uv0 = mesh.uvs[mesh.indices[primitive * 3]] * -1.0f;
            map.uv1 = mesh.uvs[mesh.indices[primitive * 3 + 1]] + uv0;
            map.uv2 = mesh.uvs[mesh.indices[primitive * 3 + 2]] + uv0;
        }
        return map;
    }
    struct Images {
        const CpuBackend& backend;
        CpuImage image(std::uint32_t index) const { return backend.image(index); }
    };

    struct LightPoint;
    // Light that a point of an emitter sends towards d, on average over the rays that find a hole there.
    Vec3 light_emission(const LightPoint& light, Vec3 d) const {
        const LightItem& item = light.item;
        const Sample2 b = light.barycentrics;
        const scene::DrawInstance& in = instances_[item.instance];
        const Material& m = materials_[in.material];
        Vec3 emission = m.emission;
        if (has(kFeatureTextures) && m.emission_tex != kNoTexture)
            emission = emission *
                       sample_texture(m.emission_tex, surface_uv(meshes_[in.mesh], item.primitive, b.x, b.y), false).color;
        if (has(kFeatureCutouts))
            emission = emission * surface_coverage(m, meshes_[in.mesh], item.primitive, b.x, b.y);
        if (has(kFeatureSpots)) emission = emission * emission_shape(profiles_[in.material], light.normal, light.axis, d);
        return emission;
    }

    // One ray of a path, for the decisions at holes.
    struct RayName {
        std::uint32_t pixel, sample, segment;
    };
    RayName ray_name(const WaveParams& w, std::uint32_t path, std::uint32_t segment) const {
        return {pixel_[path], wave_sample(w, path), segment};
    }

    // Closest hit farther away than `from`, or any hit when `any` is set, in the world at shutter time t.
    // Rays from the camera do not meet what it does not see.
    HitItem closest(Vec3 origin, Vec3 direction, float t_max, float t, bool any, RayName name, float from = 0.0f,
                    bool from_camera = false) const {
        HitItem hit{t_max, kNoHit, 0, 0.0f, 0.0f};
        tlas_.traverse(origin, direction, t_max, [&](std::uint32_t i, float& limit) {
            const scene::DrawInstance& in = instances_[i];
            if (from_camera && !in.camera_visible) return false;
            const CpuMesh& mesh = meshes_[in.mesh];
            const Affine m = lerp(in.transform.open, in.transform.close, t);
            // World-to-object through the cofactor matrix. The object-space direction is not
            // normalised, so distances stay in world units.
            const float inv_det = 1.0f / dot(m.c0, cross(m.c1, m.c2));
            auto to_object = [&](Vec3 v) {
                return vec3(dot(cross(m.c1, m.c2), v), dot(cross(m.c2, m.c0), v), dot(cross(m.c0, m.c1), v)) * inv_det;
            };
            const Vec3 o = to_object(origin - m.t), d = to_object(direction);
            bool stop = false;
            mesh.blas.traverse(o, d, limit, [&](std::uint32_t p, float& local_limit) {
                const Triangle tri{mesh.positions[mesh.indices[p * 3]], mesh.positions[mesh.indices[p * 3 + 1]],
                                   mesh.positions[mesh.indices[p * 3 + 2]]};
                float distance = local_limit, b1, b2;
                if (!intersect(tri, o, d, distance, b1, b2) || distance < from) return false;
                if (has(kFeatureCutouts) &&
                    hole_random(frame_.seed, name.pixel, name.sample, name.segment, i, p) >=
                        surface_coverage(materials_[in.material], mesh, p, b1, b2))
                    return false;
                hit.b1 = b1;
                hit.b2 = b2;
                hit.distance = limit = local_limit = distance;
                hit.instance = i;
                hit.primitive = p;
                return stop = any;
            });
            return stop;
        });
        return hit;
    }

    void trace(const WaveParams& w, std::uint32_t depth, const RayItem& ray, HitItem& hit) const {
        hit = closest(ray.origin, ray.direction, ray.t_max, time_[ray.path_id], false,
                      ray_name(w, ray.path_id, path_segment(depth)), 0.0f, depth == 0);
    }

    // Share of the light that arrives from the distance t_max, at shutter time t: all, nothing, or what panes let through.
    Vec3 visibility(Vec3 origin, Vec3 direction, float t_max, float t, RayName name) const {
        if (!has(kFeaturePanes))
            return vec3(closest(origin, direction, t_max, t, true, name).instance == kNoHit ? 1.0f : 0.0f);
        PaneCrossing c = begin_crossing();
        float from = 0.0f;
        for (std::uint32_t face = 0; face < kMaxPaneFaces; ++face) {
            const HitItem hit = closest(origin, direction, t_max, t, false, name, from);
            if (hit.instance == kNoHit) return end_crossing(c);
            const scene::DrawInstance& in = instances_[hit.instance];
            Material m = materials_[in.material];
            if (!is_pane(m)) break;
            if (m.base_color_tex != kNoTexture)  // nothing else counts for a pane
                m.base_color = m.base_color * sample_texture(m.base_color_tex, surface_uv(meshes_[in.mesh], hit.primitive, hit.b1, hit.b2), false).color;
            const Triangle tri = world_triangle(in, hit.primitive, lerp(in.transform.open, in.transform.close, t));
            const float cosine = -dot(normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0)), direction);
            c = cross_face(c, m, hit.distance, f_abs(cosine), cosine > 0.0f);
            if (is_black(c.transmittance)) break;
            from = behind_hole(hit.distance);
        }
        return vec3(0.0f);
    }

    // A point chosen on one of the lights, at shutter time t.
    struct LightPoint {
        LightItem item;  // `pick_pdf` is the chance that it had
        std::uint32_t index;
        Vec3 position, normal, axis;
        float double_area;
        Sample2 barycentrics;
    };
    LightPoint sample_light(Sample2 u, float t) const {
        const auto light = static_cast<std::uint32_t>(
            std::upper_bound(lights_.begin(), lights_.end() - 1, u.x,
                             [](float x, const LightItem& l) { return x < l.cdf; }) -
            lights_.begin());
        const LightItem& item = lights_[light];
        return light_point(light, item, sample_triangle(reuse_after_pick(u, item.cdf, item.pick_pdf)), t);
    }
    struct LightNodes {
        const LightNode* nodes;
        LightNode node(std::uint32_t i) const { return nodes[i]; }
    };
    // The same with a lamp that suits a query. The chance of that takes the place of its share of all light.
    LightPoint sample_light(const LightQuery& query, Sample2 u, float t) const {
        const LightPick pick = sample_light_tree(LightNodes{light_tree_.nodes.data()}, query, u.x);
        LightItem item = lights_[pick.light];
        item.pick_pdf = pick.pdf;
        u.x = pick.u;
        return light_point(pick.light, item, sample_triangle(u), t);
    }
    float light_chance(const LightQuery& query, std::uint32_t light) const {
        return light_tree_pdf(LightNodes{light_tree_.nodes.data()}, query, light_tree_.trails[light]);
    }
    LightPoint light_point(std::uint32_t light, const LightItem& item, Sample2 b, float t) const {
        const scene::DrawInstance& in = instances_[item.instance];
        const Affine m = lerp(in.transform.open, in.transform.close, t);
        const Triangle tri = world_triangle(in, item.primitive, m);
        const Vec3 point = tri.v0 * (1.0f - b.x - b.y) + tri.v1 * b.x + tri.v2 * b.y;
        const Vec3 area_normal = cross(tri.v1 - tri.v0, tri.v2 - tri.v0);
        const float double_area = length(area_normal);
        const Vec3 normal = area_normal / double_area;
        return {item, light, offset_origin(point, normal), normal, m.c0, double_area, b};
    }

    // A direction towards the environment map or the sun, whichever `source` says. No density means no sample.
    struct SkyPoint {
        Vec3 direction, radiance;
        float pdf;
    };
    SkyPoint sample_sky(std::uint32_t source, Sample2 u, Sample2 v) const {
        if (source == kFromSun) return {sample_sun(sky_, u), sky_.sun_radiance, sun_pdf(sky_)};
        const TableSlot y = table_slot(u.y, sky_.map_height), x = table_slot(u.x, sky_.map_width);
        const SkyTexel& in_rows = sky_table_.entries[y.index];
        const std::uint32_t row = v.x < in_rows.threshold ? y.index : in_rows.alias;
        const SkyTexel* columns = &sky_table_.entries[sky_.map_height + std::size_t{row} * sky_.map_width];
        const std::uint32_t column = v.y < columns[x.index].threshold ? x.index : columns[x.index].alias;
        const Vec2 uv = texel_uv(column, row, x.fraction, y.fraction, sky_.map_width, sky_.map_height);
        const Vec3 d = equirect_direction(uv);
        return {d, sample_texture(frame_.environment_tex, uv, true).color, map_pdf(columns[column].density, d)};
    }

    // What a ray sees that leaves the scene. Scattered ones share the map and the sun with the light samples.
    // `mirrored`: see MirrorPath, for the sun.
    Vec3 sky_radiance(Vec3 d, bool scattered, float pdf, float mirrored) const {
        Vec3 sum = frame_.environment;
        if (has(kFeatureEnvironmentMap)) {
            const Vec2 uv = equirect_uv(d);
            float weight = 1.0f;
            if (scattered) {
                const std::size_t texel = texel_at(uv, sky_.map_width, sky_.map_height);
                weight = mis_power(pdf, sky_.map_share * map_pdf(sky_table_.entries[sky_.map_height + texel].density, d));
            }
            sum = sum + sample_texture(frame_.environment_tex, uv, true).color * weight;
        }
        if (has(kFeatureSun) && in_sun(sky_, d)) {
            const float light_pdf = sky_.sun_share * sun_pdf(sky_);
            float weight = scattered ? mis_power(pdf, light_pdf) : 1.0f;
            if (has(kFeatureMirrors) && mirrors_.lights.sun_share > 0.0f) weight = mis_with_mirrors(weight, light_pdf * mirrored);
            sum = sum + sky_.sun_radiance * weight;
        }
        return sum;
    }

    // What the fog does to a segment of a path: it dims whatever lies at the end of it and adds the light that it
    // scatters once towards the start.
    void medium(const WaveParams& w, std::uint32_t depth, const RayItem& ray, const HitItem& hit) {
        const std::uint32_t path = ray.path_id;
        if (medium_[path] != kNoMedium) return;
        const float end = hit.instance == kNoHit ? ray.t_max : hit.distance;
        const Vec3 throughput = throughput_[path];
        const FogPassage passage = fog_passage(fog_, ray.origin, ray.direction, end);
        throughput_[path] = throughput * passage.transmittance;
        if (depth >= frame_.max_bounces) return;
        const Vec3 scattered = throughput * fog_.scatter_albedo;
        radiance_[path] = radiance_[path] + scattered * fog_.inscatter_radiance * (1.0f - passage.transmittance);
        const bool lamps = frame_.light_count > 0, sun = has(kFeatureSun);
        if (!lamps && !sun) return;

        const std::uint32_t dim = kDimMedium + depth * kDimsPerSegment;
        const float survival = fog_survival(throughput, passage.opacity, depth);
        if (survival < 1.0f && random(w, path, dim + kDimMediumRoulette).y >= survival) return;
        Vec3 light = vec3(0.0f);
        if (lamps) light = fog_light(w, depth, path, ray, end, passage.opacity);
        if (sun) light = light + fog_sun(w, depth, path, ray, end, passage.opacity);
        radiance_[path] = radiance_[path] + light * (scattered / survival);
    }

    // The same for the sun.
    Vec3 fog_sun(const WaveParams& w, std::uint32_t depth, std::uint32_t path, const RayItem& ray, float end,
                 float opacity) {
        const std::uint32_t dim = kDimMedium + depth * kDimsPerSegment;
        const std::uint32_t count = fog_sun_samples(depth, frame_.light_count > 0);
        const Sample2 disc = random(w, path, dim + kDimMediumSun);
        const float along = random(w, path, dim + kDimMediumRoulette).x;
        Vec3 sum = vec3(0.0f);
        for (std::uint32_t k = 0; k < count; ++k) {
            const FogSun s = sample_fog_sun(fog_, sky_, ray.origin, ray.direction, end, opacity,
                                            (static_cast<float>(k) + along) / static_cast<float>(count), rotate_r2(disc, k));
            if (is_black(s.radiance)) continue;
            extra_shadow_rays_.fetch_add(1, std::memory_order_relaxed);
            sum = sum + s.radiance * visibility(s.point, s.direction, 1e30f, time_[path],
                                                ray_name(w, path, fog_segment(depth, 1 + k)));
        }
        return sum / static_cast<float>(count);
    }

    // One estimate of the light that a segment of length `end` scatters from lamps towards its start. Candidates are a
    // point on a lamp and one on the segment each. One is traced, chosen by the light that it would bring if nothing were
    // in the way (resampled importance sampling, Talbot et al. 2005).
    Vec3 fog_light(const WaveParams& w, std::uint32_t depth, std::uint32_t path, const RayItem& ray, float end,
                   float opacity) {
        const std::uint32_t dim = kDimMedium + depth * kDimsPerSegment, count = fog_candidates(depth);
        const Sample2 pick = random(w, path, dim + kDimMediumLight), along = random(w, path, dim + kDimMediumDistance);
        const float t = time_[path];
        const LightQuery query = light_along_segment(ray.origin, ray.direction, end, fog_.anisotropy_g);
        Selection s = begin_selection(along.y);
        Vec3 value = vec3(0.0f), place = vec3(0.0f), way = vec3(0.0f);
        float target = 0.0f, distance = 0.0f;
        for (std::uint32_t i = 0; i < count; ++i) {
            Sample2 u = rotate_r2(pick, i);
            u.x = (static_cast<float>(i) + pick.x) / static_cast<float>(count);
            const LightPoint light = has(kFeatureLightTree) ? sample_light(query, u, t) : sample_light(u, t);
            const FogPoint d = sample_fog_point(fog_, ray.origin, ray.direction, end, opacity, light.position,
                                                fraction(along.x + static_cast<float>(i) * 0.61803399f));
            if (!(d.pdf > 0.0f)) continue;
            const Vec3 point = ray.origin + ray.direction * d.distance;
            const Vec3 to_light = light.position - point;
            const float length_ = length(to_light);
            const Vec3 wi = to_light / length_;
            const float light_pdf = area_to_solid_angle(light.item.pick_pdf * 2.0f / light.double_area, length_ * length_,
                                                        -dot(light.normal, wi));
            if (!(light_pdf > 0.0f)) continue;
            const Vec3 v = light_emission(light, -wi) *
                           (d.reached * phase_hg(fog_.anisotropy_g, dot(ray.direction, wi)) *
                            fog_transmittance(fog_, point, wi, length_) /
                            (light_pdf * d.pdf * static_cast<float>(count)));
            const float weight = luminance(v);
            s = select_finite(s, weight);
            if (!s.taken) continue;
            value = v;
            target = weight;
            place = point;
            way = wi;
            distance = length_;
        }
        if (!(target > 0.0f)) return vec3(0.0f);
        extra_shadow_rays_.fetch_add(1, std::memory_order_relaxed);
        return value * contribution_weight(s.sum, target) *
               visibility(place, way, distance, t, ray_name(w, path, fog_segment(depth, 0)));
    }

    Triangle world_triangle(const scene::DrawInstance& in, std::uint32_t primitive, const Affine& m) const {
        const CpuMesh& mesh = meshes_[in.mesh];
        return {transform_point(m, mesh.positions[mesh.indices[primitive * 3]]),
                transform_point(m, mesh.positions[mesh.indices[primitive * 3 + 1]]),
                transform_point(m, mesh.positions[mesh.indices[primitive * 3 + 2]])};
    }

    void shade(const WaveParams& w, std::uint32_t depth, const RayItem& ray, const HitItem& hit, Queue<RayItem>& next) {
        const std::uint32_t path = ray.path_id;
        Vec3 throughput = throughput_[path];
        if (hit.instance == kNoHit) {
            if (depth == 0 && !aov_.empty()) aov_[path] = no_aov();
            const float mirrored =
                has(kFeatureMirrors) && depth > 0 ? mirror_density_at(mirror_paths_[path].density, 0.0f) : 0.0f;
            radiance_[path] =
                radiance_[path] + throughput * sky_radiance(ray.direction, depth > 0, bsdf_pdf_[path], mirrored);
            return;
        }
        if (has(kFeatureGlass) && medium_[path] != kNoMedium)
            throughput = throughput * absorb(materials_[medium_[path]].absorption, hit.distance);
        const float t = time_[path];
        const scene::DrawInstance& in = instances_[hit.instance];
        const CpuMesh& mesh = meshes_[in.mesh];
        Material material = materials_[in.material];
        const Affine m = lerp(in.transform.open, in.transform.close, t);
        const Triangle tri = world_triangle(in, hit.primitive, m);
        const Vec2 uv = surface_uv(mesh, hit.primitive, hit.b1, hit.b2);
        TextureFootprint footprint = no_footprint();
        RayCone cone = cones_[path];
        cone.width += cone.spread * hit.distance;
        if (has(kFeatureTextures)) {
            footprint = cone_footprint(triangle_map(mesh, hit.primitive, tri), ray.direction, cone.width, false,
                                       random(w, path, kDimTextures + depth).x);
            material = textured(Images{*this}, material, uv, footprint, false);
        }
        const float b0 = 1.0f - hit.b1 - hit.b2;
        const Vec3 position = tri.v0 * b0 + tri.v1 * hit.b1 + tri.v2 * hit.b2;
        const Vec3 area_normal = cross(tri.v1 - tri.v0, tri.v2 - tri.v0);
        const float double_area = length(area_normal);
        const Vec3 ng = area_normal / double_area;
        Vec3 ns = ng;
        if (!mesh.normals.empty()) {
            const Vec3 n = mesh.normals[mesh.indices[hit.primitive * 3]] * b0 +
                           mesh.normals[mesh.indices[hit.primitive * 3 + 1]] * hit.b1 +
                           mesh.normals[mesh.indices[hit.primitive * 3 + 2]] * hit.b2;
            ns = normalize(transform_normal(m, n));
        }
        const Vec3 wo = -ray.direction;
        SurfaceNormals normals = orient_normals(ng, ns, wo);
        const Tangents tangents = triangle_tangents(mesh, hit.primitive, tri);
        if (has(kFeatureNormalMaps) && material.normal_tex != kNoTexture) {
            const NormalSample n = sample_normals(image(material.normal_tex), uv, footprint);
            normals.shading =
                mapped_normal(normals.geometric, normals.shading, wo, tangents, n.value, material.normal_strength);
            material = with_spread(material, n.spread);
        }
        if (depth == 0 && !aov_.empty()) aov_[path] = surface_aov(material, normals.shading);

        const bool sky_lit = has(kFeatureEnvironmentMap | kFeatureSun);
        // Is this the mirror on a way that the surface before may have found by a light sample? Then what `width` is.
        float mirror = 0.0f;
        CurvedTriangle curved{};
        const float last_pdf = bsdf_pdf_[path];
        if (has(kFeatureMirrors) && mirror_paths_[path].receiver != 0 && normals.front) {
            mirror = mirrors_.instances[hit.instance].width;
            if (mirror != 0.0f) curved = curved_triangle(mesh, hit.primitive, tri, m);
            if (mirror != 0.0f && !usable_mirror(curved)) mirror = 0.0f;
        }
        if (normals.front && in.first_light != kNoLight) {
            float weight = 1.0f;
            if (depth > 0) {
                const std::uint32_t lamp = in.first_light + hit.primitive;
                const float share = lights_[lamp].pick_pdf;
                // The chance that the light sample of the surface before had to choose this lamp. It took none for smooth
                // glass.
                const float pick = has(kFeatureLightTree) && bsdf_pdf_[path] != kDeltaPdf
                                       ? light_chance(light_query(light_vertices_[path]), lamp) : share;
                const float distance = hit.distance + f_max(straight_[path], 0.0f);
                float light_pdf = area_to_solid_angle(pick * 2.0f / double_area, distance * distance, dot(ng, wo));
                if (sky_lit) light_pdf *= sky_.lamp_share;
                weight = mis_power(bsdf_pdf_[path], light_pdf);
                if (has(kFeatureMirrors) && small_lamp(mirrors_.instances[hit.instance], distance))  // whose samples go by the share
                    weight = mis_with_mirrors(weight, light_pdf * (share / pick) *
                                                          mirror_density_at(mirror_paths_[path].density, 1.0f / distance));
            }
            if (has(kFeatureSpots)) weight *= emission_shape(profiles_[in.material], ng, m.c0, wo);
            radiance_[path] = radiance_[path] + throughput * material.emission * weight;
        }
        if (depth >= frame_.max_bounces) return;

        const std::uint32_t dim = kDimBounce + depth * kDimsPerBounce;
        const bool whole_surface = has(kFeatureLayers | kFeatureRoughGlass);
        const Frame frame =
            material.anisotropy > 0.0f ? surface_frame(normals.shading, tangents) : make_frame(normals.shading);
        const Vec3 wo_local = to_local(frame, wo);
        const Vec3 origin = offset_origin(position, normals.geometric);
        const float eta = normals.front ? 1.0f / material.ior : material.ior;
        // Where a path is on the other side of the surface.
        const Vec3 origin_behind = offset_origin(position, -normals.geometric);
        const std::uint32_t medium = medium_[path];
        const std::uint32_t medium_behind =
            material.transmission > 0.0f ? (normals.front ? in.material : kNoMedium) : medium;
        const bool receiver =
            has(kFeatureMirrors) && medium == kNoMedium && depth + 1 < frame_.max_bounces && mirror_receiver(material);
        if (receiver && random(w, path, kDimMirror + depth * kDimsPerMirror + kDimMirrorChance).x < kMirrorChance)
            mirror_jobs_.push({origin, normals.geometric, normals.shading, wo, throughput, material.base_color,
                               material.roughness, material.metallic, material.clearcoat_roughness, in.material, path});

        const bool two_sided = whole_surface && crosses(material);
        const LightVertex lit_at = light_vertex(position, normals.shading, wo, material, two_sided);
        if (frame_.light_count > 0 || sky_lit) {
            const Sample2 u = random(w, path, dim + kDimLight);
            LightChoice choice{kFromLamps, 1.0f, u};
            if (sky_lit) choice = choose_light(sky_, u);
            LightPoint light{};
            SkyPoint sky{};
            bool behind = false;
            Vec3 start = origin, wi{};
            float distance = 1e30f, light_pdf = 0.0f;
            if (choice.source != kFromLamps) {
                if (choice.share > 0.0f) sky = sample_sky(choice.source, choice.u, random(w, path, kDimSkyTable + depth));
                wi = sky.direction;
                light_pdf = sky.pdf * choice.share;
                behind = two_sided && dot(normals.geometric, wi) < 0.0f;
                start = behind ? origin_behind : origin;
            } else if (choice.share > 0.0f) {
                light = has(kFeatureLightTree) ? sample_light(light_query(lit_at), choice.u, t) : sample_light(choice.u, t);
                if (verify_ && has(kFeatureLightTree) && light.item.pick_pdf != light_chance(light_query(lit_at), light.index))
                    light_mismatch_.fetch_add(1, std::memory_order_relaxed);
                behind = two_sided && dot(normals.geometric, light.position - position) < 0.0f;
                start = behind ? origin_behind : origin;
                const Vec3 to_light = light.position - start;
                distance = length(to_light);
                wi = to_light / distance;
                light_pdf = area_to_solid_angle(light.item.pick_pdf * 2.0f / light.double_area, distance * distance,
                                                -dot(light.normal, wi));
                if (sky_lit) light_pdf *= choice.share;
            }
            const Vec3 wi_local = to_local(frame, wi);
            const float side = behind ? -1.0f : 1.0f;
            if (light_pdf > 0.0f && side * wi_local.z > 0.0f && side * dot(normals.geometric, wi) > 0.0f) {
                const Vec3 emission = choice.source == kFromLamps ? light_emission(light, -wi) : sky.radiance;
                Vec3 contribution;
                // Density of a light sample by way of this mirror over that of the scattered ray and this sample.
                float odds = 0.0f;
                if (mirror > 0.0f && !behind && choice.source != kFromMap &&
                    (choice.source == kFromSun ? mirrors_.lights.sun_share > 0.0f
                                               : small_lamp(mirrors_.instances[light.item.instance], distance)))
                    odds = mirrors_.lights.ratio / last_pdf *
                           mirror_density_at(mirror_density(curved, hit.b1, hit.b2, ray.origin, wi, mirror),
                                             choice.source == kFromSun ? 0.0f : 1.0f / distance) *
                           (choice.source == kFromSun ? 1.0f : lights_[light.index].pick_pdf / light.item.pick_pdf);
                if (whole_surface) {
                    const ScatterEval e = eval_surface(material, wo_local, wi_local, eta);
                    const float weight = mis_with_mirrors(mis_power(light_pdf, e.pdf), odds);
                    contribution = throughput * e.value * emission * (weight / light_pdf);
                } else {
                    BrdfEval e = eval_brdf(material, wo_local, wi_local);
                    if (has(kFeatureGlass)) {
                        e.f = e.f * (1.0f - material.transmission);
                        e.pdf *= 1.0f - material.transmission;
                    }
                    const float weight = mis_with_mirrors(mis_power(light_pdf, e.pdf), odds) * wi_local.z / light_pdf;
                    contribution = throughput * e.f * emission * weight;
                }
                const std::uint32_t through = behind ? medium_behind : medium;
                if (has(kFeatureGlass) && through != kNoMedium)
                    contribution = contribution * absorb(materials_[through].absorption, distance);
                else if (has(kFeatureFog))
                    contribution = contribution * fog_transmittance(fog_, start, wi, distance);
                if (!is_black(contribution)) {
                    ShadowRayItem s;
                    s.origin = start;
                    s.t_max = distance;
                    s.direction = wi;
                    s.shutter_t = t;
                    s.radiance = contribution;
                    s.path_id = path;
                    shadows_.push(s);
                }
            }
        }

        Sample2 lobe = random(w, path, dim + kDimLobeAndRoulette);
        Vec3 wi, next_origin = origin;
        float pdf, way = kNoStraightWay;
        float filter_pdf;  // what texture filters take for it, see BrdfSample
        MirrorPath mirrored{vec3(0.0f), receiver ? 1u : 0u};
        float mirror_pdf = 0.0f;  // chance of this scattering, if light samples may have come by it
        if (has(kFeatureGlass) && lobe.x < material.transmission && !rough_glass(material)) {
            const GlassSample s =
                sample_glass(normals.geometric, normals.shading, wo, eta, lobe.x / material.transmission);
            wi = s.wi;
            pdf = filter_pdf = kDeltaPdf;
            if (mirror < 0.0f && !s.refracted && mirrors_at(normals.shading, wo, wi)) {
                mirror_pdf = material.transmission * fresnel_refraction(f_min(dot(normals.shading, wo), 1.0f), eta).reflectance;
                way = 0.0f;  // light samples by way of this mirror go on through panes
            }
            if (s.refracted) {
                throughput = throughput * material.base_color;
                next_origin = origin_behind;
                medium_[path] = medium_behind;
                if (straight_[path] >= 0.0f && is_pane(material)) {
                    pdf = bsdf_pdf_[path];
                    way = straight_[path] + hit.distance;
                    if (has(kFeatureMirrors)) mirrored.density = mirror_paths_[path].density;
                }
            }
        } else if (whole_surface) {
            const BrdfSample s = sample_surface(material, wo_local, eta, lobe.x, random(w, path, dim + kDimBsdf));
            if (s.pdf <= 0.0f) return;
            wi = to_world(frame, s.wi);
            const bool behind = s.wi.z < 0.0f;
            const float height = dot(normals.geometric, wi);
            if (behind ? height >= 0.0f : height <= 0.0f) return;
            throughput = throughput * s.weight;
            pdf = s.pdf;
            filter_pdf = s.filter_pdf;
            if (mirror > 0.0f && !behind) mirror_pdf = pdf;
            if (behind) {
                mirrored.receiver = 0u;
                next_origin = origin_behind;
                medium_[path] = medium_behind;
            }
            if (medium_[path] == kNoMedium) way = 0.0f;
        } else {
            if (has(kFeatureGlass)) lobe.x = (lobe.x - material.transmission) / (1.0f - material.transmission);
            const BrdfSample s = sample_brdf(material, wo_local, lobe.x, random(w, path, dim + kDimBsdf));
            if (s.pdf <= 0.0f) return;
            wi = to_world(frame, s.wi);
            if (dot(normals.geometric, wi) <= 0.0f) return;
            throughput = throughput * s.weight;
            pdf = has(kFeatureGlass) ? s.pdf * (1.0f - material.transmission) : s.pdf;
            filter_pdf = has(kFeatureGlass) ? s.filter_pdf * (1.0f - material.transmission) : s.filter_pdf;
            if (mirror > 0.0f) mirror_pdf = pdf;
            if (medium == kNoMedium) way = 0.0f;
        }
        const float survival = roulette_survival(throughput, depth);
        if (is_black(throughput) || lobe.y >= survival) return;
        throughput_[path] = throughput / survival;
        bsdf_pdf_[path] = pdf;
        if (filter_pdf != kDeltaPdf) light_vertices_[path] = lit_at;  // not for smooth glass, nor panes
        if (has(kFeatureMirrors)) {
            if (mirror_pdf > 0.0f)
                mirrored.density = mirror_density(curved, hit.b1, hit.b2, ray.origin, wi, mirror) *
                                   (mirrors_.lights.ratio / (last_pdf * mirror_pdf));
            mirror_paths_[path] = mirrored;
        }
        straight_[path] = way;
        if (!(way > 0.0f)) cone.spread += frame_.cone_scale * bounce_spread(filter_pdf);  // unless straight on through a pane
        cones_[path] = cone;
        next.push({next_origin, 1e30f, wi, path});
    }

    void shadow(const WaveParams& w, std::uint32_t depth, const ShadowRayItem& s) {
        if (s.shutter_t != time_[s.path_id]) time_mismatch_.fetch_add(1, std::memory_order_relaxed);
        const RayName name = ray_name(w, s.path_id, light_segment(depth));
        radiance_[s.path_id] =
            radiance_[s.path_id] + s.radiance * visibility(s.origin, s.direction, s.t_max, s.shutter_t, name);
    }

    static CurvedTriangle curved_triangle(const CpuMesh& mesh, std::uint32_t primitive, const Triangle& t, const Affine& m) {
        if (mesh.normals.empty())
            return {t.v0, t.v1 - t.v0, t.v2 - t.v0, cross(t.v1 - t.v0, t.v2 - t.v0), vec3(0.0f), vec3(0.0f)};
        const Vec3 n0 = transform_normal(m, mesh.normals[mesh.indices[primitive * 3]]);
        return {t.v0, t.v1 - t.v0, t.v2 - t.v0, n0, transform_normal(m, mesh.normals[mesh.indices[primitive * 3 + 1]]) - n0,
                transform_normal(m, mesh.normals[mesh.indices[primitive * 3 + 2]]) - n0};
    }

    // Density and value of what a surface scatters.
    ScatterEval scattering(const Material& m, Vec3 wo, Vec3 wi) const {
        if (has(kFeatureLayers | kFeatureRoughGlass)) return eval_surface(m, wo, wi, 1.0f / m.ior);
        const BrdfEval e = eval_brdf(m, wo, wi);
        return {e.f * wi.z, e.pdf, e.filter_pdf};
    }

    // One light sample of a rough surface by way of all mirrors: every point of them that reflects the light towards the
    // surface counts, and one is traced, chosen by the light that it would bring if nothing were in the way.
    void mirror(const WaveParams& w, std::uint32_t depth, const MirrorJob& job) {
        const std::uint32_t path = job.path_id, dim = kDimMirror + depth * kDimsPerMirror;
        const Sample2 choice = random(w, path, dim + kDimMirrorChoice), u = random(w, path, dim + kDimMirrorLight);
        const Sample2 slope = sample_mirror_slope(random(w, path, dim + kDimMirrorSlope));
        const float t = time_[path];
        const bool from_lamp = choice.x < mirrors_.lights.lamp_share;
        LightPoint light{};
        MirrorQuery query{job.origin, vec3(0.0f), !from_lamp};
        if (from_lamp) {
            light = sample_light(u, t);  // by its share, as what matters is where the mirrors are
            query.light = light.position;
            if (!(mirrors_.instances[light.item.instance].lamp_radius2 > 0.0f)) return;
        } else {
            query.light = sample_sun(sky_, u);
        }
        const float sky_share = has(kFeatureEnvironmentMap | kFeatureSun) ? (from_lamp ? sky_.lamp_share : sky_.sun_share) : 1.0f;
        Material receiver = materials_[job.material];
        receiver.base_color = job.base_color;
        receiver.roughness = job.roughness;
        receiver.metallic = job.metallic;
        receiver.clearcoat_roughness = job.clearcoat_roughness;
        const Frame frame = make_frame(job.shading);
        const Vec3 wo = to_local(frame, job.wo);
        const float length_ = f_sqrt(slope.x * slope.x + slope.y * slope.y);

        Selection s = begin_selection(choice.y);
        Vec3 value = vec3(0.0f), place = vec3(0.0f);
        float target = 0.0f;
        for (std::uint32_t i = 0; i < mirrors_.lights.node_count;) {
            const MirrorNode& node = mirrors_.nodes[i];
            if (!may_reflect(node, query, job.geometric, length_)) {
                i = node.skip;
                continue;
            }
            ++i;
            for (std::uint32_t k = node.first; k < node.first + node.count; ++k) {
                const MirrorTriangle& triangle = mirrors_.triangles[k];
                if (!faces_light(triangle.shape, query, job.geometric)) continue;
                const float width = f_max(triangle.width, 0.0f);
                const MirrorPatch bent = mirror_patch(triangle.shape, slope.x * width, slope.y * width);
                for (std::uint32_t part = 1; part != 0;) {
                    MirrorSolution x = next_mirror(bent, query, part);
                    part = x.node;
                    if (x.found) x = settle_mirror(bent, query, x);
                    if (!x.found) continue;
                    const Vec3 v = mirrored_light(job, receiver, frame, wo, triangle, x, query, light, sky_share);
                    const float weight = luminance(v);
                    if (!(weight > 0.0f) || is_inf_bits(weight)) continue;
                    s = select(s, weight);
                    if (!s.taken) continue;
                    value = v;
                    target = weight;
                    const CurvedTriangle& c = triangle.shape;
                    place = offset_origin(c.v0 + c.e1 * x.b1 + c.e2 * x.b2, normalize(cross(c.e1, c.e2)));
                }
            }
        }
        if (!(target > 0.0f)) return;
        // No pane may be on the way to the mirror.
        const Vec3 way = place - job.origin;
        const float distance = length(way);
        extra_shadow_rays_.fetch_add(1, std::memory_order_relaxed);
        if (closest(job.origin, way / distance, distance, t, true, ray_name(w, path, to_mirror_segment(depth))).instance != kNoHit)
            return;
        extra_shadow_rays_.fetch_add(1, std::memory_order_relaxed);
        Vec3 on = query.light;
        float end = 1e30f;
        if (from_lamp) {
            on = light.position - place;
            end = length(on);
            on = on / end;
        }
        radiance_[path] =
            radiance_[path] + value * contribution_weight(s.sum, target) *
                                  visibility(place, on, end, t, ray_name(w, path, from_mirror_segment(depth)));
    }

    // What a solution brings if nothing is in the way.
    Vec3 mirrored_light(const MirrorJob& job, const Material& receiver, const Frame& frame, Vec3 wo,
                        const MirrorTriangle& triangle, const MirrorSolution& x, const MirrorQuery& query,
                        const LightPoint& light, float share) const {
        const CurvedTriangle& c = triangle.shape;
        const Vec3 point = c.v0 + c.e1 * x.b1 + c.e2 * x.b2;
        Vec3 way = point - job.origin, on = query.light;
        const float near_end = length(way);
        way = way / near_end;
        const Vec3 wi = to_local(frame, way);
        if (!(wi.z > 0.0f && dot(job.geometric, way) > 0.0f)) return vec3(0.0f);
        float far_end = 1e30f, light_pdf = share * sun_pdf(sky_);
        if (!query.far) {
            on = query.light - point;
            far_end = length(on);
            on = on / far_end;
            if (!small_lamp(mirrors_.instances[light.item.instance], far_end)) return vec3(0.0f);
            light_pdf = share * area_to_solid_angle(light.item.pick_pdf * 2.0f / light.double_area, far_end * far_end,
                                                    -dot(light.normal, on));
            if (!(light_pdf > 0.0f)) return vec3(0.0f);
        }
        const ScatterEval first = scattering(receiver, wo, wi);
        const float density = mirror_density_at(mirror_density(c, x.b1, x.b2, job.origin, on, triangle.width),
                                                query.far ? 0.0f : 1.0f / far_end);
        if (!(first.pdf > 0.0f && density > 0.0f)) return vec3(0.0f);
        const Material& m = materials_[instances_[triangle.instance].material];
        const Vec3 n = normalize(c.n0 + c.n1 * x.b1 + c.n2 * x.b2);
        const float odds = mirrors_.lights.ratio * light_pdf * density / first.pdf;
        // The light sample that the mirror takes itself has its own chance to choose the lamp.
        if (has(kFeatureLightTree) && !query.far) {
            const LightVertex lit_at = light_vertex(point, n, -way, m, has(kFeatureLayers | kFeatureRoughGlass) && crosses(m));
            light_pdf *= light_chance(light_query(lit_at), light.index) / light.item.pick_pdf;
        }
        ScatterEval second;
        if (triangle.width < 0.0f) {
            second.pdf = m.transmission * fresnel_refraction(f_min(-dot(n, way), 1.0f), 1.0f / m.ior).reflectance;
            second.value = vec3(second.pdf);
            light_pdf = 0.0f;
        } else {
            const Frame f = make_frame(n);
            second = scattering(m, to_local(f, -way), to_local(f, on));
        }
        Vec3 v = job.throughput * first.value * second.value * mirror_weight(odds, first.pdf, light_pdf, second.pdf) *
                 (query.far ? sky_.sun_radiance : light_emission(light, -on));
        if (has(kFeatureFog))
            v = v * (fog_transmittance(fog_, job.origin, way, near_end) * fog_transmittance(fog_, point, on, far_end));
        return v;
    }

    void accumulate(const WaveParams& w, std::uint32_t local_pixel, PixelArray<Vec3>& film) {
        Vec3 sum = vec3(0.0f);
        for (std::uint32_t s = 0; s < w.sample_count; ++s) {
            const Vec3 c = radiance_[local_pixel * w.sample_count + s];
            if (is_nan_bits(c.x) || is_nan_bits(c.y) || is_nan_bits(c.z)) {
                nan_count_.fetch_add(1, std::memory_order_relaxed);
            } else if (is_inf_bits(c.x) || is_inf_bits(c.y) || is_inf_bits(c.z)) {
                inf_count_.fetch_add(1, std::memory_order_relaxed);
            } else {
                sum = sum + c;
            }
        }
        const std::uint32_t pixel = nth_pixel(w, local_pixel);
        film[pixel] = film[pixel] + sum;
    }

    void measure_pilot(const WaveParams& w, std::uint32_t local_pixel) {
        float& sum = pilot_[w.first_pixel + local_pixel];
        for (std::uint32_t s = 0; s < w.sample_count; ++s)
            sum += shown_sample(radiance_[local_pixel * w.sample_count + s], frame_.exposure_scale);
    }

    void accumulate_aov(const WaveParams& w, std::uint32_t local_pixel) {
        SurfaceAov sum = no_aov();
        for (std::uint32_t s = 0; s < w.sample_count; ++s) {
            const SurfaceAov a = aov_[local_pixel * w.sample_count + s];
            if (!is_finite_aov(a)) {
                nan_count_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            sum.albedo = sum.albedo + a.albedo;
            sum.normal = sum.normal + a.normal;
        }
        SurfaceAov& film = aov_film_[nth_pixel(w, local_pixel)];
        film.albedo = film.albedo + sum.albedo;
        film.normal = film.normal + sum.normal;
    }

    std::shared_ptr<const scene::SceneState> state_;
    std::vector<CpuMesh> meshes_;
    std::vector<Material> materials_;
    std::vector<CpuTexture> textures_;  // by scene::TextureViews
    std::vector<scene::DrawInstance> instances_;
    std::vector<LightItem> lights_;
    SkyLights sky_{};
    std::shared_ptr<const scene::TextureDesc> sky_source_;  // of the table
    scene::SkyTable sky_table_;
    std::vector<EmissionProfile> profiles_;  // by material
    scene::MirrorScene mirrors_;             // built once it is asked for
    bool mirrors_built_ = false;
    scene::LightTree light_tree_;  // empty until it is wanted
    bool verify_ = false;
    Bvh tlas_;

    FrameParams frame_{};
    CameraMotion camera_motion_{};
    std::uint32_t features_ = 0;
    Fog fog_{};
    std::vector<std::uint32_t> pixel_;  // of every path
    std::vector<float> time_;  // PathTimeSOA: the single source of truth for every ray's time
    std::vector<Vec3> throughput_, radiance_;
    std::vector<float> bsdf_pdf_;
    std::vector<LightVertex> light_vertices_;  // the last surface that scattered the path
    std::vector<std::uint32_t> medium_;  // the glass a path is in, by its material, or kNoMedium
    std::vector<float> straight_;        // how far a path has gone straight on through panes, see layers.h
    std::atomic<std::uint32_t> extra_shadow_rays_{0};
    std::vector<RayCone> cones_;
    std::vector<HitItem> hits_;
    std::vector<SurfaceAov> aov_, aov_film_;  // by path and by pixel; empty unless asked for
    // Of adaptive sampling, by pixel but for the list, and empty without it.
    std::vector<float> pilot_;
    std::vector<std::uint32_t> counts_, listed_;
    bool extra_ = false;  // is the wave one of the extra samples?
    std::vector<HitItem> seen_;
    Queue<RayItem> rays_[2];
    Queue<ShadowRayItem> shadows_;
    std::vector<MirrorPath> mirror_paths_;  // these two only with kFeatureMirrors
    Queue<MirrorJob> mirror_jobs_;
    std::atomic<std::uint64_t> nan_count_{0}, inf_count_{0}, time_mismatch_{0}, light_mismatch_{0};
};

}  // namespace

std::unique_ptr<RenderBackend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

}  // namespace sora::hal
