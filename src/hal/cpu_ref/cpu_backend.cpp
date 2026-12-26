// Layer A: the wavefront pipeline on the CPU, built from the same shared numeric headers as the
// GPU kernels. It exists to expose porting and ABI mistakes, not to be fast. Stage structure and
// queue records mirror src/hal/metal/wavefront.metal; ray traversal is this file's own.
#include <atomic>
#include <chrono>

#include "hal/cpu_ref/bvh.hpp"
#include "hal/cpu_ref/parallel.hpp"
#include "hal/render_backend.hpp"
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
    std::vector<std::uint32_t> indices;
    Bvh blas;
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

        materials_.assign(state.materials.size(), {});
        for (std::size_t i = 0; i < materials_.size(); ++i)
            if (state.materials[i].value) materials_[i] = *state.materials[i].value;
        scene::DrawList list = scene::build_draw_list(state);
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
        out.stats = {};
        out.stats.stage_ms.emplace();
        out.width = config.width;
        out.height = config.height;
        out.linear.assign(std::size_t{config.width} * config.height, vec3(0.0f));

        const auto waves = plan_waves(config);
        allocate(waves.front().pixel_count * waves.front().sample_count);
        for (const WaveParams& w : waves) run_wave(w, out);
        out.stats.waves = static_cast<std::uint32_t>(waves.size());
        out.stats.samples = std::uint64_t{config.width} * config.height * config.spp;

        const auto tone = Clock::now();
        out.rgba8.resize(out.linear.size() * 4);
        parallel_for(static_cast<std::uint32_t>(out.linear.size()), [&](std::uint32_t i) {
            out.linear[i] = out.linear[i] / static_cast<float>(config.spp);
            const Vec3 c = apply_look(config.look, tonemap_agx(out.linear[i], frame_.exposure_scale), config.seed,
                                      i % config.width, i / config.width, config.height);
            out.rgba8[i * 4 + 0] = static_cast<std::uint8_t>(quantize_unorm8(c.x));
            out.rgba8[i * 4 + 1] = static_cast<std::uint8_t>(quantize_unorm8(c.y));
            out.rgba8[i * 4 + 2] = static_cast<std::uint8_t>(quantize_unorm8(c.z));
            out.rgba8[i * 4 + 3] = 255;
        });
        out.stats.stage_ms->tonemap = out.stats.post_ms = ms_since(tone);
        out.stats.trace_ms = ms_since(start) - out.stats.post_ms;
        out.stats.nan_count = nan_count_.exchange(0);
        out.stats.inf_count = inf_count_.exchange(0);
        out.stats.time_mismatch_count = time_mismatch_.exchange(0);
        out.stats.mean_luminance = mean_luminance(out.linear);
        out.stats.render_ms = ms_since(start);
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
        time_.resize(capacity);
        throughput_.resize(capacity);
        radiance_.resize(capacity);
        bsdf_pdf_.resize(capacity);
        hits_.resize(capacity);
        rays_[0].items.resize(capacity);
        rays_[1].items.resize(capacity);
        shadows_.items.resize(capacity);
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
            out.stats.path_rays += count;
            timed(ms.trace, count, [&](std::uint32_t i) { trace(in.items[i], hits_[i]); });
            timed(ms.shade, count, [&](std::uint32_t i) { shade(w, depth, in.items[i], hits_[i], next); });
            out.stats.shadow_rays += shadows_.count;
            timed(ms.shadow, shadows_.count, [&](std::uint32_t i) { shadow(shadows_.items[i]); });
        }
        timed(ms.accumulate, w.pixel_count, [&](std::uint32_t i) { accumulate(w, i, out.linear); });
    }

    Sample2 random(const WaveParams& w, std::uint32_t path, std::uint32_t dimension) const {
        return sample_2d(frame_.sampler, frame_.seed, wave_pixel(w, path), wave_sample(w, path), dimension);
    }

    void raygen(const WaveParams& w, std::uint32_t path) {
        const std::uint32_t pixel = wave_pixel(w, path);
        const Sample2 film = random(w, path, kDimFilm);
        const float x = static_cast<float>(pixel % frame_.width) + film.x;
        const float y = static_cast<float>(pixel / frame_.width) + film.y;
        time_[path] = random(w, path, kDimTime).x;
        throughput_[path] = vec3(1.0f);
        radiance_[path] = vec3(0.0f);
        bsdf_pdf_[path] = 0.0f;
        rays_[0].items[path] = {frame_.camera.position, 1e30f,
                                camera_direction(frame_.camera, x, y, static_cast<float>(frame_.width),
                                                 static_cast<float>(frame_.height)),
                                path};
    }

    // Closest hit, or any hit when `any` is set, in the world at shutter time t.
    HitItem closest(Vec3 origin, Vec3 direction, float t_max, float t, bool any) const {
        HitItem hit{t_max, kNoHit, 0, 0.0f, 0.0f};
        tlas_.traverse(origin, direction, t_max, [&](std::uint32_t i, float& limit) {
            const scene::DrawInstance& in = instances_[i];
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
                if (!intersect(tri, o, d, local_limit, hit.b1, hit.b2)) return false;
                hit.distance = limit = local_limit;
                hit.instance = i;
                hit.primitive = p;
                return stop = any;
            });
            return stop;
        });
        return hit;
    }

    void trace(const RayItem& ray, HitItem& hit) const {
        hit = closest(ray.origin, ray.direction, ray.t_max, time_[ray.path_id], false);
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
            radiance_[path] = radiance_[path] + throughput * frame_.environment;
            return;
        }
        const float t = time_[path];
        const scene::DrawInstance& in = instances_[hit.instance];
        const Material& material = materials_[in.material];
        const CpuMesh& mesh = meshes_[in.mesh];
        const Affine m = lerp(in.transform.open, in.transform.close, t);
        const Triangle tri = world_triangle(in, hit.primitive, m);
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
        const SurfaceNormals normals = orient_normals(ng, ns, wo);

        if (normals.front && in.first_light != kNoLight) {
            float weight = 1.0f;
            if (depth > 0) {
                const float pick = lights_[in.first_light + hit.primitive].pick_pdf;
                const float light_pdf =
                    area_to_solid_angle(pick * 2.0f / double_area, hit.distance * hit.distance, dot(ng, wo));
                weight = mis_power(bsdf_pdf_[path], light_pdf);
            }
            radiance_[path] = radiance_[path] + throughput * material.emission * weight;
        }
        if (depth >= frame_.max_bounces) return;

        const std::uint32_t dim = kDimBounce + depth * kDimsPerBounce;
        const Frame frame = make_frame(normals.shading);
        const Vec3 wo_local = to_local(frame, wo);
        const Vec3 origin = offset_origin(position, normals.geometric);

        if (frame_.light_count > 0) {
            const Sample2 u = random(w, path, dim + kDimLight);
            const auto light = static_cast<std::uint32_t>(
                std::upper_bound(lights_.begin(), lights_.end() - 1, u.x,
                                 [](float x, const LightItem& l) { return x < l.cdf; }) -
                lights_.begin());
            const LightItem& item = lights_[light];
            const scene::DrawInstance& lin = instances_[item.instance];
            const Triangle ltri =
                world_triangle(lin, item.primitive, lerp(lin.transform.open, lin.transform.close, t));
            const Sample2 b = sample_triangle(reuse_after_pick(u, item.cdf, item.pick_pdf));
            const Vec3 point = ltri.v0 * (1.0f - b.x - b.y) + ltri.v1 * b.x + ltri.v2 * b.y;
            const Vec3 lcross = cross(ltri.v1 - ltri.v0, ltri.v2 - ltri.v0);
            const float ldouble_area = length(lcross);
            const Vec3 ln = lcross / ldouble_area;
            const Vec3 to_light = offset_origin(point, ln) - origin;
            const float distance = length(to_light);
            const Vec3 wi = to_light / distance;
            const Vec3 wi_local = to_local(frame, wi);
            const float light_pdf =
                area_to_solid_angle(item.pick_pdf * 2.0f / ldouble_area, distance * distance, -dot(ln, wi));
            if (light_pdf > 0.0f && wi_local.z > 0.0f && dot(normals.geometric, wi) > 0.0f) {
                const BrdfEval e = eval_brdf(material, wo_local, wi_local);
                const float weight = mis_power(light_pdf, e.pdf) * wi_local.z / light_pdf;
                const Vec3 contribution = throughput * e.f * materials_[lin.material].emission * weight;
                if (!is_black(contribution)) {
                    ShadowRayItem s;
                    s.origin = origin;
                    s.t_max = distance;
                    s.direction = wi;
                    s.shutter_t = t;
                    s.radiance = contribution;
                    s.path_id = path;
                    shadows_.push(s);
                }
            }
        }

        const Sample2 lobe = random(w, path, dim + kDimLobeAndRoulette);
        const BrdfSample s = sample_brdf(material, wo_local, lobe.x, random(w, path, dim + kDimBsdf));
        if (s.pdf <= 0.0f) return;
        const Vec3 wi = to_world(frame, s.wi);
        if (dot(normals.geometric, wi) <= 0.0f) return;
        throughput = throughput * s.weight;
        const float survival = roulette_survival(throughput, depth);
        if (is_black(throughput) || lobe.y >= survival) return;
        throughput_[path] = throughput / survival;
        bsdf_pdf_[path] = s.pdf;
        next.push({origin, 1e30f, wi, path});
    }

    void shadow(const ShadowRayItem& s) {
        if (s.shutter_t != time_[s.path_id]) time_mismatch_.fetch_add(1, std::memory_order_relaxed);
        if (closest(s.origin, s.direction, s.t_max, s.shutter_t, true).instance == kNoHit)
            radiance_[s.path_id] = radiance_[s.path_id] + s.radiance;
    }

    void accumulate(const WaveParams& w, std::uint32_t local_pixel, std::vector<Vec3>& film) {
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
        film[w.first_pixel + local_pixel] = film[w.first_pixel + local_pixel] + sum;
    }

    std::shared_ptr<const scene::SceneState> state_;
    std::vector<CpuMesh> meshes_;
    std::vector<Material> materials_;
    std::vector<scene::DrawInstance> instances_;
    std::vector<LightItem> lights_;
    Bvh tlas_;

    FrameParams frame_{};
    std::vector<float> time_;  // PathTimeSOA: the single source of truth for every ray's time
    std::vector<Vec3> throughput_, radiance_;
    std::vector<float> bsdf_pdf_;
    std::vector<HitItem> hits_;
    Queue<RayItem> rays_[2];
    Queue<ShadowRayItem> shadows_;
    std::atomic<std::uint64_t> nan_count_{0}, inf_count_{0}, time_mismatch_{0};
};

}  // namespace

std::unique_ptr<RenderBackend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

}  // namespace sora::hal
