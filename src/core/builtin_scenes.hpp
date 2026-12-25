// Built-in test scenes: furnace, cornell, multilight, moving_shadow.
#pragma once

#include <string_view>
#include <vector>

#include "core/scene.hpp"

namespace sora::scene {

std::vector<std::string_view> builtin_scene_names();

// Throws std::invalid_argument for an unknown name. The returned session is already committed
// at t = 0; feed evaluate(t) back into commit() to move in time.
Program make_builtin_scene(std::string_view name);

Mesh make_quad();                    // unit square in the xz plane, facing +y
Mesh make_box();                     // unit cube centred on the origin, facing out
Mesh make_sphere(int subdivisions);  // unit icosphere with smooth normals

}  // namespace sora::scene
