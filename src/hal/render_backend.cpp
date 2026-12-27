#include "hal/render_backend.hpp"

#include "sora/shared/tonemap.h"

#include <algorithm>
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
    f.camera = scene::camera_basis(state.camera, c.width, c.height);
    f.environment = state.environment;
    f.exposure_scale = std::exp2(c.exposure_ev);
    f.width = c.width;
    f.height = c.height;
    f.seed = c.seed;
    f.sampler = c.sampler;
    f.max_bounces = c.max_bounces;
    f.light_count = light_count;
    f.total_spp = c.spp;
    f.environment_tex = state.environment_map ? static_cast<std::uint32_t>(state.textures.size()) : kNoTexture;
    f.lens = scene::camera_lens(state.camera);
    // The fast mode is a plain pinhole, without distortion.
    if (c.mode == RenderMode::kPathTrace) f.optics = scene::camera_optics(state.camera);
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

}  // namespace sora::hal
