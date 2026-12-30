// Builds the tree of include/sora/shared/light_tree.h over the lamps of a scene.
#pragma once

#include <cstdint>
#include <vector>

#include "core/scene.hpp"
#include "sora/shared/light_tree.h"

namespace sora::scene {

// One lamp for as long as the shutter is open.
struct LightBounds {
    Vec3 low, high;
    Vec3 axis;                // unit length
    float normal_angle = 0;   // from the axis to the farthest normal, pi for any
    float edge_cos = 0;       // of the angle from the normal beyond which it is dark
    double power = 0;
};
std::vector<LightBounds> light_bounds(const SceneState& state, const DrawList& list);

struct LightTree {
    std::vector<LightNode> nodes;      // the root first; 2n - 1 for n lamps
    std::vector<std::uint32_t> trails;  // by lamp, see light_tree_pdf()
};
LightTree build_light_tree(const std::vector<LightBounds>& lights);

// Is there anything to choose from, where a backend uses the tree: for lamps in fog?
bool wants_light_tree(const SceneState& state, std::size_t lights);

inline std::size_t light_tree_nodes(std::size_t lights) { return lights > 0 ? 2 * lights - 1 : 0; }

}  // namespace sora::scene
