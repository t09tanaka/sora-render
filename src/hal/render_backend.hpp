// Thin hardware abstraction: a backend synchronises snapshots and renders frames.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/scene.hpp"
#include "hal/look.hpp"
#include "hal/pixel_array.hpp"
#include "hal/temporal.hpp"
#include "sora/shared/adaptive.h"
#include "sora/shared/wave_types.h"

namespace sora::hal {

enum class RenderMode {
    kPathTrace,  // unbiased reference: every pixel is the plain mean of independent paths
    kFast,       // reservoir reuse and a spatiotemporal denoiser on top of a few paths per pixel
};

// Most samples per pixel of the fast mode. Half precision holds their number in each chain and its mean.
inline constexpr std::uint32_t kMaxFastSpp = 1024;
// What the fast mode knows of scene::features(). It draws scenes that have more, but as if they did not: without
// anisotropy, with thin sheets that let no light through, with rough glass as smooth glass, with panes that block shadow rays and with a camera that stays where it is
// at shutter open.
inline constexpr std::uint32_t kFastFeatures = kFeatureTextures | kFeatureCutouts | kFeatureGlass |
                                               kFeatureEnvironmentMap | kFeatureFog | kFeatureNormalMaps |
                                               kFeatureSun | kFeatureSpots | kFeatureHidden | kFeatureCoating;

struct RenderConfig {
    RenderMode mode = RenderMode::kPathTrace;
    std::uint32_t width = 1280;
    std::uint32_t height = 720;
    std::uint32_t spp = 16;
    std::uint32_t max_bounces = 8;  // scattering events per path
    std::uint32_t seed = 1;
    std::uint32_t sampler = kSamplerSobol;    // path tracing mode only, which knows all three
    float exposure_ev = 0.0f;                    // display only
    Look look;                                   // display only
    std::uint32_t max_wave_rays = kMaxWaveRays;  // batch capacity, at most kMaxWaveRays
    // Path tracing mode only: look textures up over what a ray stands for. False: at the points that rays hit, which is
    // what an unfiltered reference needs.
    bool texture_filter = true;
    // The samples per pixel that the texture filter reckons with; 0 means those of the image. It makes the filter narrower
    // the more there are, so images of different `spp` converge to different ones unless this holds it still.
    std::uint32_t texture_filter_spp = 0;
    // Path tracing mode only: also look for small lamps and the sun in glossy surfaces. Without that, the few scattered
    // rays that find them there are very bright dots. The mean of the image is the same.
    bool manifold_nee = false;
    // Path tracing mode only: choose lamps by where they are and which way they face, not by their power alone. The mean of
    // the image is the same, but for the cases in section 2.4 of docs/RENDERING_CONTRACT.md.
    bool light_tree = true;
    // Path tracing mode only: every pixel gets `adaptive_min_spp` samples, and more of them, up to `spp`, where its neighbours
    // turned out to differ: until the standard error of the pixel is about `adaptive_threshold`, on the scale of the displayed
    // image from 0 to 1. No pixel changes its mean, see adaptive.h. Not with kSamplerBlueNoise.
    bool adaptive = false;
    std::uint32_t adaptive_min_spp = 4;
    float adaptive_threshold = 0.02f;
    // Path tracing mode only, and only through render_in_steps(): the image also counts what the frames before gathered of the
    // light on the same surfaces, see `continues`. A filter with a bias, unlike all else in this mode: light that changes
    // may lag behind a little, see docs/RENDERING_CONTRACT.md. The first frame of a sequence has nothing to reuse.
    bool temporal = false;
    // For tests of the path tracing mode, in RenderStats::light_mismatch_count: is the chance with which a light sample
    // chooses its lamp the one that a scattered ray from there would reckon with?
    bool verify = false;
    bool aov = false;  // path tracing mode only: also the images RenderOutput::albedo and ::normal
    std::uint32_t image_spp = 0;  // samples per pixel of the whole image, if this is only a part of them; 0 means `spp`
    bool profile = false;  // measure RenderStats::stage_ms or kernel_ms, at some cost in speed

    // The caller changes the linear image and calls develop() itself: render_in_steps() may leave out the displayed one.
    bool undeveloped = false;

    bool continues = false;  // this frame follows the backend's previous one; false forgets all history, if the mode has any

    // Fast mode only.
    bool restir = true;      // reuse light samples across frames and pixels
    bool denoise = true;     // off: the plain mean of this frame's samples
    bool hidden = false;     // nobody will see this frame, it only leaves a history to the next: no images
};

// What one upload_snapshot() call actually transferred and rebuilt.
struct UploadStats {
    std::uint64_t vertex_upload_bytes = 0;    // meshes the backend had not seen before
    std::uint64_t vertex_reupload_bytes = 0;  // vertex data sent again for a known mesh
    std::uint64_t index_bytes = 0;
    std::uint64_t texture_bytes = 0;  // of new images with their smaller versions, as they are kept
    std::uint32_t blas_builds = 0;
    std::uint32_t blas_refits = 0;  // structures of meshes that were adapted to new points instead
    std::uint32_t tlas_builds = 0;
    double build_ms = 0.0;
    double blas_ms = 0.0;  // the part of it that went into acceleration structures of meshes
};

// What a sequence needs beyond its first scene.
struct MemoryDemand {
    std::vector<std::uint32_t> deforming_meshes;  // slots of the meshes whose points change between frames
    std::vector<std::uint32_t> turning_meshes;    // those of them whose triangles may turn over as well
    std::uint32_t images = 1;                     // finished images that may be waiting to be written, and the one in work
};
// GPU memory by what it is for, in bytes. Made of the sizes that the backend is about to ask for, before it does.
struct MemoryEstimate {
    std::uint64_t framebuffers = 0;             // film, finished images, glow
    std::uint64_t path_state = 0;               // of the path tracing mode
    std::uint64_t fast_state = 0;               // of the fast mode: paths, reservoirs, histories
    std::uint64_t textures = 0;                 // with their smaller versions, and the table of an environment map
    std::uint64_t geometry = 0;                 // vertices, instances, materials, lights
    std::uint64_t acceleration_structures = 0;
    std::uint64_t updates = 0;                  // for a moment: scratch memory, and new meshes beside the old ones
    std::uint64_t budget = 0;                   // what the backend allows itself, see SORA_MAX_GPU_MIB
    std::uint64_t total() const {
        return framebuffers + path_state + fast_state + textures + geometry + acceleration_structures + updates;
    }
    bool fits() const { return total() <= budget; }
};

// Stages of the wavefront path tracer. The CPU backend counts the shadow rays from fog as part of `medium`.
struct StageTimes {
    double raygen = 0, trace = 0, medium = 0, shade = 0, shadow = 0, fog_shadow = 0, accumulate = 0, tonemap = 0;
};

// GPU time of one kernel of the fast mode, summed over its dispatches.
struct KernelTime {
    const char* name;
    double ms;
};

struct RenderStats {
    double render_ms = 0.0;  // wall clock of render()
    // Its parts. On a GPU these are GPU time, which other programs may be sharing.
    double trace_ms = 0.0;    // G-buffer, direct light and paths; the reference mode does nothing else
    double restir_ms = 0.0;   // choice of light samples: candidates and reuse. Also the outlines of lights
    double denoise_ms = 0.0;  // filter, and putting albedo and antialiased edges back
    double post_ms = 0.0;     // display transform and look
    std::optional<StageTimes> stage_ms;  // of the reference mode; see RenderConfig::profile
    std::vector<KernelTime> kernel_ms;   // of the fast mode, likewise
    std::uint64_t samples = 0;  // paths started from the camera; adaptive sampling adds to config.spp
    std::uint64_t path_rays = 0;
    std::uint64_t shadow_rays = 0;
    std::uint32_t waves = 0;
    std::uint64_t peak_gpu_bytes = 0;
    // Samples whose radiance was NaN / Inf. They are left out of the film but never silently. Pixels of the
    // finished image that are, which must not happen, count as well.
    std::uint64_t nan_count = 0;
    std::uint64_t inf_count = 0;
    // Shadow rays whose shutter time differs from time[path_id]. Must be zero.
    std::uint64_t time_mismatch_count = 0;
    std::uint64_t light_mismatch_count = 0;  // see RenderConfig::verify; must be zero
    double mean_luminance = 0.0;  // linear, before tone mapping
    // Of the displayed image, see io::exposure_of(). Filled in by the caller, not by the backends.
    double clipped_white_pct = 0.0, crushed_black_pct = 0.0;
};

struct RenderOutput {
    std::uint32_t width = 0, height = 0;
    PixelArray<Vec3> linear;         // scene-referred, row 0 at the top
    PixelArray<std::uint8_t> rgba8;  // AgX, display-encoded
    PixelArray<Vec3> albedo, normal;  // means of SurfaceAov, row 0 at the top; empty without RenderConfig::aov
    RenderStats stats;
};

class RenderBackend {
public:
    virtual ~RenderBackend() = default;
    virtual const char* name() const = 0;
    virtual UploadStats upload_snapshot(const scene::Snapshot& snapshot) = 0;
    // Optional: the next `poses` uploads belong to one shutter interval, in which things move little, and the first of them
    // is from its middle.
    virtual void begin_interval(std::uint32_t) {}
    // Optional: does now what the first render() of the uploaded scene would otherwise have to do, such
    // as compiling shaders.
    virtual void prepare(const RenderConfig&) {}
    // What rendering this would take, without allocating any of it. Nothing for a backend without GPU memory, or that
    // cannot tell.
    virtual std::optional<MemoryEstimate> estimate_memory(const RenderConfig&, const scene::SceneState&, const MemoryDemand&) {
        return {};
    }
    // Lets go of the images that `output` holds; their memory may be used again.
    virtual void render(const RenderConfig& config, RenderOutput& output) = 0;
    // What the ray through the middle of each pixel meets at the time `shutter_t` of the uploaded scene, from 0 for shutter
    // open to 1, through a pinhole. For RenderConfig::temporal; throws in a backend that has none. The result stays as it is
    // until the next call.
    virtual std::span<const HitItem> seen_surfaces(const RenderConfig&, float shutter_t);

    TemporalHistory history;  // of render_in_steps()
};

std::unique_ptr<RenderBackend> make_cpu_backend();
// Throws std::runtime_error when no ray-tracing capable Metal device is present.
std::unique_ptr<RenderBackend> make_metal_backend();
std::unique_ptr<RenderBackend> make_cuda_backend();
// `name` is "cpu", "metal" or "cuda".
std::unique_ptr<RenderBackend> make_backend(const std::string& name);

// Shared by the backends.
void validate(const RenderConfig& config);
// Something that a scene or a shot asks for and the mode does not draw.
struct DroppedFeature {
    std::string feature, detail;
};
// `camera` as it renders; `blur`: is anything to move while the shutter is open?
std::vector<DroppedFeature> dropped_features(const RenderConfig& config, const scene::SceneState& state,
                                             const scene::Camera& camera, bool blur);
FrameParams make_frame_params(const RenderConfig& config, const scene::SceneState& state, std::uint32_t light_count);
// Splits the frame into batches of at most config.max_wave_rays paths.
std::vector<WaveParams> plan_waves(const RenderConfig& config);

// Does this image have pixels with more samples than others?
bool samples_adaptively(const RenderConfig& config);
// The waves of the samples that all pixels get then.
std::vector<WaveParams> plan_pilot(const RenderConfig& config);
// Chooses the samples of every pixel by the pilots of its neighbours, sums of shown_sample() by pixel. Fills in `counts`, samples by pixel, and `pixels`, those
// that get more than the pilot, the ones with the most first. The waves have at most `capacity` paths, and their
// first_pixel is a place in `pixels`.
std::vector<WaveParams> plan_extra_samples(const RenderConfig& config, std::span<const float> pilot,
                                           std::span<std::uint32_t> counts, std::span<std::uint32_t> pixels,
                                           std::uint32_t capacity);
std::uint64_t path_count(const std::vector<WaveParams>& waves);
double mean_luminance(std::span<const Vec3> linear);
// Fills in what follows from the finished linear image: the displayed one and its mean luminance.
void develop(const RenderConfig& config, const CameraBasis& camera, RenderOutput& output);

// For meshes whose points change from part to part, the middle one is the best to build their acceleration structures for,
// from which they are adapted to the others. The parts before and after it follow in their order.
enum class PartOrder { kByTime, kMiddleFirst };

// Renders a frame in which things turn or change their shape while the shutter is open. The interval is cut into up to
// `steps` parts without gaps, each with its share of the samples and a scene of its own, and the image is the mean of all
// samples. `part` returns what brings the session to the part [from, to] of the interval, where 0 is shutter open and 1
// shutter close. Within a part the camera and all transforms move without steps; only points stand still.
// The path tracing mode only, unless `steps` is 1, which is an ordinary render().
UploadStats render_in_steps(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& config,
                            std::uint32_t steps, const std::function<scene::SceneDelta(float from, float to)>& part,
                            RenderOutput& output, PartOrder order = PartOrder::kByTime);
// The same with parts of any length: `cuts` are the ascending times from 0 to 1 at which they begin and end. Every part
// gets at least one sample, and its mean counts by its length. With fewer samples than parts, the shortest are joined.
UploadStats render_in_steps(RenderBackend& backend, scene::SceneSession& session, const RenderConfig& config,
                            const std::vector<float>& cuts,
                            const std::function<scene::SceneDelta(float from, float to)>& part, RenderOutput& output,
                            PartOrder order = PartOrder::kByTime);

}  // namespace sora::hal
