#include "hal/render_backend.hpp"

#include "core/baked_texture.hpp"
#include "hal/cpu_ref/parallel.hpp"
#include "sora/shared/tonemap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
    if (c.look.film > kFilmLog) throw std::invalid_argument("unknown film stock");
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
    if (c.texture_filter) f.cone_scale = 1.0f / std::sqrt(static_cast<float>(std::max(c.spp, c.image_spp)));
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
    sum.tlas_builds += s.tlas_builds;
    sum.build_ms += s.build_ms;
}

// All but render_ms and mean_luminance.
void add(RenderStats& sum, const RenderStats& s) {
    sum.trace_ms += s.trace_ms;
    sum.post_ms += s.post_ms;
    if (s.stage_ms) {
        if (!sum.stage_ms) sum.stage_ms.emplace();
        for (double StageTimes::* stage : {&StageTimes::raygen, &StageTimes::trace, &StageTimes::medium, &StageTimes::shade,
                                           &StageTimes::shadow, &StageTimes::accumulate, &StageTimes::tonemap})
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
}

}  // namespace

UploadStats render_in_steps(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& config,
                            std::uint32_t steps, const std::function<scene::SceneDelta(float from, float to)>& part,
                            RenderOutput& out) {
    validate(config);
    steps = std::clamp(steps, 1u, config.spp);
    if (steps == 1) {
        const UploadStats upload = backend.upload_snapshot(session.commit(part(0.0f, 1.0f)));
        backend.render(config, out);
        return upload;
    }
    if (config.mode != RenderMode::kPathTrace)
        throw std::invalid_argument("only the path tracing mode renders a frame in steps");
    UploadStats uploads;
    RenderStats stats;
    std::vector<Vec3> sum(std::size_t{config.width} * config.height, vec3(0.0f));
    CameraBasis camera{};
    RenderConfig step = config;
    step.look = {};  // develop() applies it to the sum
    step.image_spp = config.spp;
    double render_ms = 0.0;
    for (std::uint32_t k = 0; k < steps; ++k) {
        const auto first = static_cast<std::uint32_t>(std::uint64_t{config.spp} * k / steps);
        const auto last = static_cast<std::uint32_t>(std::uint64_t{config.spp} * (k + 1) / steps);
        // The time that a part covers is in proportion to its samples, so that all of them count the same.
        const auto share = [&](std::uint32_t s) { return static_cast<float>(s) / static_cast<float>(config.spp); };
        const scene::Snapshot snapshot = session.commit(part(share(first), share(last)));
        add(uploads, backend.upload_snapshot(snapshot));
        const auto start = std::chrono::steady_clock::now();
        if (k == 0) camera = make_frame_params(config, *snapshot.state, 0).camera;
        step.spp = last - first;
        step.seed = config.seed + k * 0x9e3779b9u;  // far away from the seeds of the frames before and after
        backend.render(step, out);
        add(stats, out.stats);
        parallel_for(static_cast<std::uint32_t>(sum.size()), [&](std::uint32_t i) {
            sum[i] = sum[i] + out.linear[i] * static_cast<float>(step.spp);
        });
        if (k + 1 == steps) {
            const auto post = std::chrono::steady_clock::now();
            parallel_for(static_cast<std::uint32_t>(sum.size()), [&](std::uint32_t i) {
                out.linear[i] = sum[i] / static_cast<float>(config.spp);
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

}  // namespace sora::hal
