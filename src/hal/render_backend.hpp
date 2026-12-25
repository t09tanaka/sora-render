// Thin hardware abstraction: a backend synchronises snapshots and renders frames.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/scene.hpp"
#include "sora/shared/wave_types.h"

namespace sora::hal {

struct RenderConfig {
    std::uint32_t width = 1280;
    std::uint32_t height = 720;
    std::uint32_t spp = 16;
    std::uint32_t max_bounces = 8;  // scattering events per path
    std::uint32_t seed = 1;
    std::uint32_t sampler = kSamplerSobol;
    float exposure_ev = 0.0f;                    // display only
    std::uint32_t max_wave_rays = kMaxWaveRays;  // batch capacity, at most kMaxWaveRays
};

// What one upload_snapshot() call actually transferred and rebuilt.
struct UploadStats {
    std::uint64_t vertex_upload_bytes = 0;    // meshes the backend had not seen before
    std::uint64_t vertex_reupload_bytes = 0;  // vertex data sent again for a known mesh
    std::uint64_t index_bytes = 0;
    std::uint32_t blas_builds = 0;
    std::uint32_t tlas_builds = 0;
    double build_ms = 0.0;
};

struct StageTimes {
    double raygen = 0, trace = 0, shade = 0, shadow = 0, accumulate = 0, tonemap = 0;
};

struct RenderStats {
    StageTimes stage_ms;
    double render_ms = 0.0;  // wall clock of render()
    std::uint64_t path_rays = 0;
    std::uint64_t shadow_rays = 0;
    std::uint32_t waves = 0;
    std::uint64_t peak_gpu_bytes = 0;
    // Samples whose radiance was NaN / Inf. They are left out of the film but never silently.
    std::uint64_t nan_count = 0;
    std::uint64_t inf_count = 0;
    // Shadow rays whose shutter time differs from time[path_id]. Must be zero.
    std::uint64_t time_mismatch_count = 0;
    double mean_luminance = 0.0;  // linear, before tone mapping
};

struct RenderOutput {
    std::uint32_t width = 0, height = 0;
    std::vector<Vec3> linear;         // scene-referred, row 0 at the top
    std::vector<std::uint8_t> rgba8;  // AgX, display-encoded
    RenderStats stats;
};

class RenderBackend {
public:
    virtual ~RenderBackend() = default;
    virtual const char* name() const = 0;
    virtual UploadStats upload_snapshot(const scene::Snapshot& snapshot) = 0;
    virtual void render(const RenderConfig& config, RenderOutput& output) = 0;
};

std::unique_ptr<RenderBackend> make_cpu_backend();
// Throws std::runtime_error when no ray-tracing capable Metal device is present.
std::unique_ptr<RenderBackend> make_metal_backend();
// `name` is "cpu" or "metal".
std::unique_ptr<RenderBackend> make_backend(const std::string& name);

// Shared by the backends.
void validate(const RenderConfig& config);
FrameParams make_frame_params(const RenderConfig& config, const scene::SceneState& state, std::uint32_t light_count);
// Splits the frame into batches of at most config.max_wave_rays paths.
std::vector<WaveParams> plan_waves(const RenderConfig& config);
double mean_luminance(const std::vector<Vec3>& linear);

}  // namespace sora::hal
