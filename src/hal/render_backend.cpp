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

std::span<const HitItem> RenderBackend::seen_surfaces(const RenderConfig&, float) {
    throw std::invalid_argument(std::string("the ") + name() + " backend has no temporal reuse");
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
    if (c.adaptive) {
        if (c.mode != RenderMode::kPathTrace) throw std::invalid_argument("adaptive sampling needs the path tracing mode");
        // Its neighbours are related, so what they tell about a pixel would shift its mean.
        if (c.sampler == kSamplerBlueNoise)
            throw std::invalid_argument("adaptive sampling needs pixels that are independent, which those of the blue-noise sampler are not");
        if (c.adaptive_min_spp == 0 || c.adaptive_min_spp > (1u << 20))
            throw std::invalid_argument("adaptive sampling needs at least one sample per pixel to begin with");
        if (!(c.adaptive_threshold >= 0.0f)) throw std::invalid_argument("the adaptive threshold must not be negative");
    }
    if (c.temporal && c.mode != RenderMode::kPathTrace)
        throw std::invalid_argument("temporal reuse is for the path tracing mode; the fast mode always has its own");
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

bool samples_adaptively(const RenderConfig& c) { return c.adaptive && c.spp > c.adaptive_min_spp; }

std::vector<WaveParams> plan_pilot(const RenderConfig& c) {
    RenderConfig pilot = c;
    pilot.spp = c.adaptive_min_spp;
    return plan_waves(pilot);
}

std::vector<WaveParams> plan_extra_samples(const RenderConfig& c, std::span<const float> pilot,
                                           std::span<std::uint32_t> counts, std::span<std::uint32_t> pixels,
                                           std::uint32_t capacity) {
    const int width = static_cast<int>(c.width), height = static_cast<int>(c.height);
    const std::uint32_t count = c.width * c.height, least = c.adaptive_min_spp;
    std::vector<float> means(count);
    parallel_for(count, [&](std::uint32_t i) { means[i] = pilot[i] / static_cast<float>(least); });
    parallel_for(count, [&](std::uint32_t i) {
        const int x = static_cast<int>(i % c.width), y = static_cast<int>(i / c.width);
        const int x0 = std::max(x - kGuideRadius, 0), x1 = std::min(x + kGuideRadius, width - 1);
        const int y0 = std::max(y - kGuideRadius, 0), y1 = std::min(y + kGuideRadius, height - 1);
        // The pixel itself is skipped, not subtracted from a sum: the rounding of that would still depend on it.
        RingSums ring{0.0f, 0.0f};
        for (int v = y0; v <= y1; ++v) {
            const float* row = &means[static_cast<std::size_t>(v) * c.width];
            for (int u = x0; u <= x1; ++u)
                if (u != x || v != y) ring = add_neighbour(ring, row[u]);
        }
        const std::uint32_t neighbours = static_cast<std::uint32_t>((x1 - x0 + 1) * (y1 - y0 + 1) - 1);
        counts[i] = neighbours > 0
                        ? adaptive_samples(ring_variance(ring, neighbours, least), c.adaptive_threshold, least, c.spp)
                        : c.spp;
    });

    // Sorted by their number of samples, otherwise in the order of the image. Whoever takes sample s is then in front.
    const std::uint32_t step = adaptive_step(least, c.spp), blocks = (c.spp - least + step - 1) / step;
    const auto blocks_of = [&](std::uint32_t i) { return (counts[i] - least + step - 1) / step; };
    std::vector<std::uint32_t> with(blocks + 1, 0);  // pixels with so many blocks of extra samples
    for (std::uint32_t i = 0; i < count; ++i) ++with[blocks_of(i)];
    std::vector<std::uint32_t> place(blocks + 1, 0);  // where those begin
    for (std::uint32_t b = blocks; b > 1; --b) place[b - 1] = place[b] + with[b];
    std::vector<WaveParams> waves;
    for (std::uint32_t b = 0; b < blocks;) {
        const std::uint32_t takers = place[b + 1] + with[b + 1];
        std::uint32_t end = b + 1;
        while (end < blocks && with[end] == 0) ++end;  // nobody stops here
        const std::uint32_t first = least + b * step, last = std::min(least + end * step, c.spp);
        b = end;
        if (takers == 0) break;
        // At least four of each pixel, if there are as many, so that neighbouring paths see much the same.
        const std::uint32_t samples = std::min({last - first, capacity, std::max(capacity / takers, 4u)});
        const std::uint32_t tile = std::min(takers, capacity / samples);
        for (std::uint32_t s = first; s < last; s += samples)
            for (std::uint32_t p = 0; p < takers; p += tile)
                waves.push_back({p, std::min(tile, takers - p), s, std::min(samples, last - s)});
    }
    for (std::uint32_t i = 0; i < count; ++i)
        if (const std::uint32_t b = blocks_of(i)) pixels[place[b]++] = i;
    return waves;
}

std::uint64_t path_count(const std::vector<WaveParams>& waves) {
    std::uint64_t sum = 0;
    for (const WaveParams& w : waves) sum += std::uint64_t{w.pixel_count} * w.sample_count;
    return sum;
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

// Notes what the camera sees in the middle of the shutter interval, if that is in the part [from, to] of it, which is uploaded.
void look_at_middle(RenderBackend& backend, const RenderConfig& config, const scene::Snapshot& snapshot, float from, float to,
                    SeenFrame& seen) {
    if (!config.temporal || seen.state || to < 0.5f) return;
    seen.time = (0.5f - from) / (to - from);
    seen.hits = backend.seen_surfaces(config, seen.time);
    seen.state = snapshot.state;
}

// A part of the shutter interval. `weight` is what its mean counts for; all of them add up to the samples of the frame.
struct Part {
    float from, to;
    std::uint32_t samples;
    float weight;
};

UploadStats render_parts(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& asked,
                         const std::vector<Part>& parts,
                         const std::function<scene::SceneDelta(float from, float to)>& part, RenderOutput& out,
                         PartOrder first) {
    RenderConfig config = asked;
    config.aov = asked.aov || asked.temporal;  // which tells by them what is in a pixel
    const auto finish = [&](const CameraBasis& camera, const SeenFrame& seen) {
        if (config.temporal) backend.history.accumulate(config, seen, out);
        else backend.history.forget();
        if (!asked.aov) out.albedo = out.normal = {};
        if (!config.undeveloped) develop(config, camera, out);
    };
    backend.begin_interval(first == PartOrder::kMiddleFirst ? static_cast<std::uint32_t>(parts.size()) : 1u);
    if (parts.size() == 1) {
        const scene::Snapshot snapshot = session.commit(part(0.0f, 1.0f));
        const UploadStats upload = backend.upload_snapshot(snapshot);
        backend.render(config, out);
        if (!config.temporal) {
            backend.history.forget();
            return upload;
        }
        const auto start = std::chrono::steady_clock::now();
        SeenFrame seen;
        look_at_middle(backend, config, snapshot, 0.0f, 1.0f, seen);
        finish(make_frame_params(config, *snapshot.state, 0).camera, seen);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        out.stats.post_ms += ms;
        out.stats.render_ms += ms;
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
    SeenFrame seen;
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
        if (config.adaptive) {
            // The parts share the pilot. ring_variance() counts detail by the length of that, so a part asks for its share
            // of the other samples by itself.
            const float share = parts[k].weight / static_cast<float>(config.spp);
            step.adaptive_min_spp = std::max(1u, static_cast<std::uint32_t>(static_cast<float>(config.adaptive_min_spp) * share + 0.5f));
        }
        step.seed = config.seed + k * 0x9e3779b9u;  // far away from the seeds of the frames before and after
        backend.render(step, out);
        if (parts[k].from < 0.5f) look_at_middle(backend, config, snapshot, parts[k].from, parts[k].to, seen);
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
            finish(camera, seen);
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
