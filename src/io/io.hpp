// File formats at the edge of the program: images, scenes and shots in, images and diagnostics out.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/review.hpp"
#include "core/scene.hpp"
#include "hal/render_backend.hpp"

namespace sora::io {

// 8-bit RGBA, already display-encoded; tagged as sRGB. Creates missing parent directories. For QOI see
// qoi.hpp.
void write_png(const std::string& path, std::uint32_t width, std::uint32_t height,
               std::span<const std::uint8_t> rgba8);
// PNG, QOI, Radiance HDR and whatever else the system reads. `srgb` says what 8-bit values are: colours, or plain numbers
// such as roughness. Throws std::runtime_error.
scene::TextureDesc load_image(const std::string& path, bool srgb);
// The same for a PNG or JPEG file in memory, which `name` stands for in messages. Data other than colours are kept in 8
// bits if they have no more. Only where can_decode_images().
scene::TextureDesc decode_image(std::span<const std::uint8_t> file, bool srgb, const std::string& name);
bool can_decode_images();
// A scene file, described in docs/SCENE_FILE.md. Throws std::runtime_error naming the offending key or line, or
// std::invalid_argument for values that no scene may have.
scene::Program load_scene(const std::string& path);
void write_text(const std::string& path, const std::string& text);
// Scene-referred linear RGB as raw little-endian float32, width * height * 3 values, row 0 at the
// top: numpy.fromfile(path, "<f4").reshape(height, width, 3). Creates missing parent directories.
void write_hdr(const std::string& path, std::span<const Vec3> linear);
// Everything another renderer needs to draw the same image: world geometry, materials, camera per
// frame and film settings. Throws std::runtime_error for moving instances, degenerate cameras and
// non-finite values.
std::string scene_json(const std::string& scene, const scene::SceneState& state, const hal::RenderConfig& config,
                       const std::vector<scene::Camera>& cameras);

// Display settings, by the names that the flags and "look" in a scene file have. They never change the linear image.
struct LookSettings {
    std::optional<std::string> tone_map, film_stock, film_gamut, lut;  // the last one is a path
    std::optional<float> exposure_ev, grain, bloom, bloom_threshold, halation, vignette, chromatic_aberration;
};
// kFilm* of tonemap.h, or nothing for an unknown name.
std::optional<std::uint32_t> film_stock(const std::string& name);

// A lens profile: the camera's sensor and lens, any of which may be left out. See examples/lenses.
struct LensProfile {
    std::optional<float> sensor_height_mm, focal_length_mm, f_stop, focus_distance;
    std::optional<std::uint32_t> aperture_blades;
    std::optional<float> anamorphic_squeeze, catseye, distortion_k1, distortion_k2, breathing, handheld;
};
// Like load_shot(). "name" and "comment" are free text.
LensProfile load_lens_profile(const std::string& path);

// Overrides read from a shot file; absent keys leave the defaults alone.
struct Shot {
    std::optional<Vec3> camera_position, camera_target, camera_up;
    std::optional<float> camera_vfov_deg;
    std::optional<float> aperture, f_stop, focus_distance;  // keys of "camera", as the next one
    std::optional<std::uint32_t> aperture_blades;
    std::optional<float> exposure_ev, time;
    std::optional<std::uint32_t> spp, max_bounces, seed;
    std::optional<float> shutter_angle;  // 0 to 360
    std::optional<std::uint32_t> shutter_steps;
    std::optional<double> fps;  // 1 to 1000
    // The further keys of "camera" that a lens profile has, too; its f_stop, focus_distance and aperture_blades are
    // the ones above.
    LensProfile lens;
};
inline bool valid_fps(double fps) { return fps >= 1.0 && fps <= 1000.0; }  // false for NaN
// Throws std::runtime_error naming the offending key on unknown keys or wrong types.
Shot load_shot(const std::string& path);

struct RunInfo {
    std::string backend, scene;
    hal::RenderConfig config;
    // Only the first frame of a run has setup, warm-up and initial upload costs; zero for the others.
    hal::UploadStats initial_upload;  // scene as built
    hal::UploadStats frame_upload;    // after evaluate(time)
    double setup_ms = 0.0;            // backend creation, including shader compilation
    double warmup_ms = 0.0;           // hidden frames before the first one
    double total_ms = 0.0;            // this frame's setup + warm-up + upload + render, without file output
    double io_ms = 0.0;               // writing this frame's files, on another thread
};
struct FrameFraming {
    std::uint32_t frame = 0;
    scene::Framing framing;
};
// What is known before anything is rendered: what the image will lack, whether there is room for it, and, if asked
// for, what is wrong with the scene and where its subject is.
struct Preflight {
    std::vector<std::string> warnings;  // of the files that were read, and about the estimate
    std::vector<hal::DroppedFeature> dropped;
    std::optional<hal::MemoryEstimate> memory;
    std::optional<std::vector<scene::LintIssue>> lint;
    std::optional<std::vector<FrameFraming>> framing;
    // Names what --strict does not accept: "dropped_features", "memory_budget", "lint" (fatal issues only),
    // "framing".
    std::vector<std::string> problems() const;
};
// With `preflight`, the document has its members, too.
std::string diagnostics_json(const RunInfo& info, const hal::RenderStats& stats, const Preflight* preflight = nullptr);
// "warnings", "dropped_features" and "memory_estimate", for an object that something else is in as well.
std::string preflight_members(const Preflight& preflight);
// Runs `work` with a memory pool of its own, so that whatever a failed render had allocated goes back as well.
void in_memory_pool(const std::function<void()>& work);
// One shot of a --batch file: the command line that renders it, without the program name.
struct BatchJob {
    std::vector<std::string> args;
};
// A JSON array of objects with the keys scene, scene_file, gltf, out, frames, frame_range, width, height, mode, spp,
// seed, warmup and extra_args (strings, passed on as they are). Paths are relative to the working directory, as on the
// command line. Throws std::runtime_error.
std::vector<BatchJob> load_batch(const std::string& path);
// The document of a run whose scene could not even be loaded, with what --lint makes of the reason.
std::string load_failure_json(const std::string& reason, bool refused);
// The document of a run that renders nothing. `refused`: because of --strict.
// `status` instead of "dry_run" for a run that renders something else than the frames that were asked for.
std::string preflight_json(const RunInfo& info, const Preflight& preflight, bool refused, const char* status = "dry_run");

}  // namespace sora::io
