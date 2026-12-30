#include "hal/render_backend.hpp"

#include "core/baked_texture.hpp"
#include "hal/cpu_ref/parallel.hpp"
#include "sora/shared/tonemap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace sora::hal {

std::unique_ptr<RenderBackend> make_backend(const std::string& name) {
    if (name == "cpu") return make_cpu_backend();
#if defined(SORA_HAS_METAL)
    if (name == "metal") return make_metal_backend();
#endif
#if defined(SORA_HAS_CUDA)
    if (name == "cuda") return make_cuda_backend();
#endif
    throw std::invalid_argument("unknown or unavailable backend: " + name);
}

void validate(const RenderConfig& c) {
    if (c.width == 0 || c.height == 0 || c.width > 16384 || c.height > 16384)
        throw std::invalid_argument("width and height must be in [1, 16384]");
    if (c.spp == 0 || c.spp > (1u << 20)) throw std::invalid_argument("spp must be in [1, 1048576]");
    if (c.mode == RenderMode::kFast) {
        if (c.spp > kMaxFastSpp) throw std::invalid_argument("the fast mode takes at most 1024 spp");
        // Paths are numbered with 32 bits, up to one extra sample per pixel included.
        if (std::uint64_t{c.width} * c.height * (std::uint64_t{c.spp} + 1) > UINT32_MAX)
            throw std::invalid_argument("too many samples in a frame of the fast mode");
    }
    if (c.aov && c.mode != RenderMode::kPathTrace)
        throw std::invalid_argument("albedo and normal images need the path tracing mode");
    if (c.manifold_nee && c.mode != RenderMode::kPathTrace)
        throw std::invalid_argument("light samples by way of mirrors need the path tracing mode");
    if (c.texture_filter_spp > (1u << 20)) throw std::invalid_argument("the texture filter takes at most 1048576 spp");
    if (c.sampler > kSamplerBlueNoise) throw std::invalid_argument("unknown sampler");
    if (c.max_bounces > 64) throw std::invalid_argument("max_bounces must be at most 64");
    if (c.max_wave_rays == 0 || c.max_wave_rays > kMaxWaveRays)
        throw std::invalid_argument("max_wave_rays must be in [1, 1048576]");
    if (!std::isfinite(c.exposure_ev)) throw std::invalid_argument("exposure must be finite");
    if (c.hidden && c.mode != RenderMode::kFast)
        throw std::invalid_argument("only the fast mode makes use of frames that nobody sees");
    if (!(c.look.grain >= 0.0f && c.look.grain <= 1.0f)) throw std::invalid_argument("grain must be in [0, 1]");
    const auto strength = [](float v) { return v >= 0.0f && v <= 1.0f; };
    if (!strength(c.look.bloom) || !strength(c.look.halation) || !strength(c.look.vignette) ||
        !strength(c.look.chromatic_aberration))
        throw std::invalid_argument("bloom, halation, vignette and chromatic aberration must be in [0, 1]");
    if (!(c.look.bloom_threshold >= 0.0f && std::isfinite(c.look.bloom_threshold)))
        throw std::invalid_argument("the bloom threshold must be finite and not negative");
    if (c.look.lut) validate(*c.look.lut);
    if (c.look.film > kFilmStandard) throw std::invalid_argument("unknown film stock");
}

std::vector<DroppedFeature> dropped_features(const RenderConfig& config, const scene::SceneState& state,
                                             const scene::Camera& camera, bool blur) {
    std::vector<DroppedFeature> list;
    if (config.mode != RenderMode::kFast) return list;
    constexpr std::pair<std::uint32_t, std::pair<const char*, const char*>> kLeftOut[] = {
        {kFeatureAnisotropy, {"anisotropy", "highlights are round"}},
        {kFeatureSheets, {"thin_subsurface", "thin sheets let no light through"}},
        {kFeatureRoughGlass, {"rough_glass", "it is drawn as smooth glass"}},
        {kFeaturePanes, {"panes", "thin glass blocks the light of lamps"}},
    };
    const std::uint32_t missing = scene::features(state) & ~kFastFeatures;
    for (const auto& [bit, text] : kLeftOut)
        if (missing & bit) list.push_back({text.first, text.second});
    if (scene::features(state) & kFeatureFog && scene::features(state) & kFeatureSun && state.fog.height_falloff > 0.0f &&
        !is_black(state.fog.scatter_albedo))
        list.push_back({"sun_in_fog", "fog dims the sun but does not scatter its light"});
    if (blur) list.push_back({"motion_blur", "every frame is an instant"});
    if (camera.distortion_k1 != 0.0f || camera.distortion_k2 != 0.0f)
        list.push_back({"lens_distortion", "straight lines stay straight"});
    if (scene::camera_lens(camera).radius > 0.0f)
        list.push_back({"depth_of_field", "a camera with an aperture is refused"});
    return list;
}

FrameParams make_frame_params(const RenderConfig& c, const scene::SceneState& state, std::uint32_t light_count) {
    FrameParams f{};
    scene::validate(state.camera);
    const scene::Camera camera = scene::camera_at(state.camera, state.camera.shutter_open);
    f.camera = scene::camera_basis(camera, c.width, c.height);
    f.environment = state.environment;
    f.exposure_scale = std::exp2(c.exposure_ev);
    f.width = c.width;
    f.height = c.height;
    f.seed = c.seed;
    f.sampler = c.sampler;
    f.max_bounces = c.max_bounces;
    f.light_count = light_count;
    f.total_spp = c.spp;
    f.environment_tex = state.environment_map ? scene::kEnvironmentView : kNoTexture;
    // Samples share the pixel, so each stands for less of it the more there are, and the image converges to the
    // unfiltered one.
    const std::uint32_t filter_spp = c.texture_filter_spp > 0 ? c.texture_filter_spp : std::max(c.spp, c.image_spp);
    if (c.texture_filter) f.cone_scale = 1.0f / std::sqrt(static_cast<float>(filter_spp));
    f.lens = scene::camera_lens(camera);
    // The fast mode is a plain pinhole, without distortion.
    if (c.mode == RenderMode::kPathTrace) f.optics = scene::camera_optics(camera);
    // Its reprojection and filters rebuild positions from the depth along the ray through a pixel centre.
    if (c.mode == RenderMode::kFast && f.lens.radius > 0.0f)
        throw std::invalid_argument("the fast mode has no depth of field; use the path tracing mode");
    return f;
}

std::vector<WaveParams> plan_waves(const RenderConfig& c) {
    const std::uint32_t pixels = c.width * c.height;
    const std::uint32_t tile = std::min(pixels, c.max_wave_rays);
    const std::uint32_t samples = std::clamp(c.max_wave_rays / tile, 1u, c.spp);
    std::vector<WaveParams> waves;
    for (std::uint32_t s = 0; s < c.spp; s += samples)
        for (std::uint32_t p = 0; p < pixels; p += tile)
            waves.push_back({p, std::min(tile, pixels - p), s, std::min(samples, c.spp - s)});
    return waves;
}

double mean_luminance(std::span<const Vec3> linear) {
    double sum = 0.0;
    for (Vec3 c : linear) sum += luminance(c);
    return linear.empty() ? 0.0 : sum / static_cast<double>(linear.size());
}

void develop(const RenderConfig& config, const CameraBasis& camera, RenderOutput& out) {
    // What the lens and the film add goes to the displayed image only.
    std::vector<Vec3> optics;
    if (has_optics(config.look)) optics = apply_optics(config.look, out.linear, config.width, config.height, camera);
    const Vec3* seen = optics.empty() ? out.linear.data() : optics.data();
    const float exposure_scale = std::exp2(config.exposure_ev);
    out.rgba8.resize(out.linear.size() * 4);
    parallel_for(static_cast<std::uint32_t>(out.linear.size()), [&](std::uint32_t i) {
        const Vec3 c = apply_look(config.look, display_transform(config.look.film, seen[i], exposure_scale), config.seed,
                                  i % config.width, i / config.width, config.height);
        out.rgba8[i * 4 + 0] = static_cast<std::uint8_t>(quantize_unorm8(c.x));
        out.rgba8[i * 4 + 1] = static_cast<std::uint8_t>(quantize_unorm8(c.y));
        out.rgba8[i * 4 + 2] = static_cast<std::uint8_t>(quantize_unorm8(c.z));
        out.rgba8[i * 4 + 3] = 255;
    });
    out.stats.mean_luminance = mean_luminance(out.linear);
}

namespace {

void add(UploadStats& sum, const UploadStats& s) {
    sum.vertex_upload_bytes += s.vertex_upload_bytes;
    sum.vertex_reupload_bytes += s.vertex_reupload_bytes;
    sum.texture_bytes += s.texture_bytes;
    sum.index_bytes += s.index_bytes;
    sum.blas_builds += s.blas_builds;
    sum.blas_refits += s.blas_refits;
    sum.tlas_builds += s.tlas_builds;
    sum.build_ms += s.build_ms;
    sum.blas_ms += s.blas_ms;
}

// All but render_ms and mean_luminance.
void add(RenderStats& sum, const RenderStats& s) {
    sum.trace_ms += s.trace_ms;
    sum.post_ms += s.post_ms;
    if (s.stage_ms) {
        if (!sum.stage_ms) sum.stage_ms.emplace();
        for (double StageTimes::* stage : {&StageTimes::raygen, &StageTimes::trace, &StageTimes::medium, &StageTimes::shade,
                                           &StageTimes::shadow, &StageTimes::fog_shadow, &StageTimes::accumulate, &StageTimes::tonemap})
            (*sum.stage_ms).*stage += (*s.stage_ms).*stage;
    }
    sum.samples += s.samples;
    sum.path_rays += s.path_rays;
    sum.shadow_rays += s.shadow_rays;
    sum.waves += s.waves;
    sum.peak_gpu_bytes = std::max(sum.peak_gpu_bytes, s.peak_gpu_bytes);
    sum.nan_count += s.nan_count;
    sum.inf_count += s.inf_count;
    sum.time_mismatch_count += s.time_mismatch_count;
    sum.light_mismatch_count += s.light_mismatch_count;
}

// A part of the shutter interval. `weight` is what its mean counts for; all of them add up to the samples of the frame.
struct Part {
    float from, to;
    std::uint32_t samples;
    float weight;
};

UploadStats render_parts(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& config,
                         const std::vector<Part>& parts,
                         const std::function<scene::SceneDelta(float from, float to)>& part, RenderOutput& out,
                         PartOrder first) {
    backend.begin_interval(first == PartOrder::kMiddleFirst ? static_cast<std::uint32_t>(parts.size()) : 1u);
    if (parts.size() == 1) {
        const UploadStats upload = backend.upload_snapshot(session.commit(part(0.0f, 1.0f)));
        backend.render(config, out);
        return upload;
    }
    if (config.mode != RenderMode::kPathTrace)
        throw std::invalid_argument("only the path tracing mode renders a frame in steps");
    UploadStats uploads;
    RenderStats stats;
    std::vector<Vec3> sum(std::size_t{config.width} * config.height, vec3(0.0f));
    std::vector<Vec3> albedo(config.aov ? sum.size() : 0, vec3(0.0f)), normal(albedo);
    CameraBasis camera{};
    RenderConfig step = config;
    step.look = {};  // develop() applies it to the sum
    step.image_spp = config.spp;
    double render_ms = 0.0;
    std::vector<std::uint32_t> order(parts.size());
    std::iota(order.begin(), order.end(), 0u);
    if (first == PartOrder::kMiddleFirst) {
        const auto middle = std::find_if(order.begin(), order.end(), [&](std::uint32_t k) { return parts[k].to >= 0.5f; });
        std::rotate(order.begin(), middle, middle + 1);
    }
    for (const std::uint32_t k : order) {
        const scene::Snapshot snapshot = session.commit(part(parts[k].from, parts[k].to));
        add(uploads, backend.upload_snapshot(snapshot));
        const auto start = std::chrono::steady_clock::now();
        if (k == 0) camera = make_frame_params(config, *snapshot.state, 0).camera;
        step.spp = parts[k].samples;
        step.seed = config.seed + k * 0x9e3779b9u;  // far away from the seeds of the frames before and after
        backend.render(step, out);
        add(stats, out.stats);
        parallel_for(static_cast<std::uint32_t>(sum.size()), [&](std::uint32_t i) {
            sum[i] = sum[i] + out.linear[i] * parts[k].weight;
            if (!config.aov) return;
            albedo[i] = albedo[i] + out.albedo[i] * parts[k].weight;
            normal[i] = normal[i] + out.normal[i] * parts[k].weight;
        });
        if (k == order.back()) {
            const auto post = std::chrono::steady_clock::now();
            parallel_for(static_cast<std::uint32_t>(sum.size()), [&](std::uint32_t i) {
                out.linear[i] = sum[i] / static_cast<float>(config.spp);
                if (!config.aov) return;
                out.albedo[i] = albedo[i] / static_cast<float>(config.spp);
                out.normal[i] = normal[i] / static_cast<float>(config.spp);
            });
            out.stats = std::move(stats);
            develop(config, camera, out);
            out.stats.post_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - post).count();
        }
        render_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    out.stats.render_ms = render_ms;
    return uploads;
}

}  // namespace

UploadStats render_in_steps(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& config,
                            std::uint32_t steps, const std::function<scene::SceneDelta(float from, float to)>& part,
                            RenderOutput& out, PartOrder order) {
    validate(config);
    steps = std::clamp(steps, 1u, config.spp);
    // The time that a part covers is in proportion to its samples, so that all of them count the same.
    const auto edge = [&](std::uint32_t k) { return static_cast<std::uint32_t>(std::uint64_t{config.spp} * k / steps); };
    const auto share = [&](std::uint32_t s) { return static_cast<float>(s) / static_cast<float>(config.spp); };
    std::vector<Part> parts;
    for (std::uint32_t k = 0; k < steps; ++k) {
        const std::uint32_t first = edge(k), last = edge(k + 1);
        parts.push_back({share(first), share(last), last - first, static_cast<float>(last - first)});
    }
    return render_parts(backend, session, config, parts, part, out, order);
}

UploadStats render_in_steps(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& config,
                            const std::vector<float>& cuts,
                            const std::function<scene::SceneDelta(float from, float to)>& part, RenderOutput& out,
                            PartOrder order) {
    validate(config);
    if (cuts.size() < 2 || cuts.front() != 0.0f || cuts.back() != 1.0f ||
        std::adjacent_find(cuts.begin(), cuts.end(), [](float a, float b) { return !(a < b); }) != cuts.end())
        throw std::invalid_argument("the parts of a frame need ascending cuts from 0 to 1");
    const std::vector<float> edges = scene::fewer_cuts(cuts, config.spp);
    std::vector<Part> parts;
    std::uint32_t left = config.spp;
    for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
        const float weight = (edges[k + 1] - edges[k]) * static_cast<float>(config.spp);
        const auto samples = std::max(static_cast<std::uint32_t>(weight), 1u);
        parts.push_back({edges[k], edges[k + 1], samples, weight});
    }
    // What rounding has left over goes to the parts in which a sample stands for the most, and is taken from the others.
    for (const Part& p : parts) left -= std::min(left, p.samples);
    const auto load = [](const Part& a, const Part& b) {
        return a.weight / static_cast<float>(a.samples) < b.weight / static_cast<float>(b.samples);
    };
    for (; left > 0; --left) ++std::max_element(parts.begin(), parts.end(), load)->samples;
    std::uint64_t total = 0;
    for (const Part& p : parts) total += p.samples;
    for (; total > config.spp; --total) {
        // The least harm is done where a sample stands for the least once one is gone.
        const auto after = [](const Part& p) { return p.samples > 1 ? p.weight / static_cast<float>(p.samples - 1) : INFINITY; };
        --std::min_element(parts.begin(), parts.end(), [&](const Part& a, const Part& b) { return after(a) < after(b); })->samples;
    }
    return render_parts(backend, session, config, parts, part, out, order);
}

}  // namespace sora::hal
