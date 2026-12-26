// Built-in scenes: furnace, cornell, multilight and moving_shadow for tests, cinema_rain for show.
#pragma once

#include <string_view>
#include <vector>

#include "core/scene.hpp"

namespace sora::scene {

std::vector<std::string_view> builtin_scene_names();

// Throws std::invalid_argument for an unknown name. The returned session is already committed
// at t = 0; feed evaluate(t) back into commit() to move in time.
Program make_builtin_scene(std::string_view name);

// Benchmark camera track: a slow sideways dolly with a slight pan, centred on `base`. The target moves less
// than the eye, so the view also turns a little. After kTrackFrames frames the camera goes back the way it
// came, and so on, which makes sequences of any length possible.
inline constexpr std::uint32_t kTrackFrames = 8;
Camera track_camera(const Camera& base, std::uint32_t frame);

Mesh make_quad();                    // unit square in the xz plane, facing +y
Mesh make_box();                     // unit cube centred on the origin, facing out
Mesh make_sphere(int subdivisions);  // unit icosphere with smooth normals
// The mesh stretched by `scale`, with texture coordinates in units of length: every triangle is projected along the axis
// it faces most, so that images stand upright on walls.
Mesh box_mapped(const Mesh& mesh, Vec3 scale = {1, 1, 1});

Program make_cinema_rain();  // a wet street at night, in cinema_rain.cpp

}  // namespace sora::scene
