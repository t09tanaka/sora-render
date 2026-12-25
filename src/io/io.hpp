// File formats at the edge of the program: PNG out, shot JSON in, diagnostics JSON out.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/scene.hpp"
#include "hal/render_backend.hpp"

namespace sora::io {

// 8-bit RGBA, already display-encoded; tagged as sRGB. Creates missing parent directories.
void write_png(const std::string& path, std::uint32_t width, std::uint32_t height,
               const std::vector<std::uint8_t>& rgba8);
void write_text(const std::string& path, const std::string& text);

// Overrides read from a shot file; absent keys leave the defaults alone.
struct Shot {
    std::optional<Vec3> camera_position, camera_target, camera_up;
    std::optional<float> camera_vfov_deg;
    std::optional<float> exposure_ev, time;
    std::optional<std::uint32_t> spp, max_bounces, seed;
};
// Throws std::runtime_error naming the offending key on unknown keys or wrong types.
Shot load_shot(const std::string& path);

struct RunInfo {
    std::string backend, scene;
    hal::RenderConfig config;
    hal::UploadStats initial_upload;  // scene as built
    hal::UploadStats frame_upload;    // after evaluate(time)
    double setup_ms = 0.0;            // backend creation, including shader compilation
    double total_ms = 0.0;            // setup + upload + render, without file output
};
std::string diagnostics_json(const RunInfo& info, const hal::RenderStats& stats);

}  // namespace sora::io
