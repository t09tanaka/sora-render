// What light samples by way of mirrors need to know about a scene, see sora/shared/manifold.h.
#pragma once

#include <vector>

#include "core/scene.hpp"
#include "sora/shared/manifold.h"

namespace sora::scene {

struct MirrorScene {
    MirrorLights lights{};
    std::vector<MirrorNode> nodes;          // these two are empty if there is nothing to do
    std::vector<MirrorTriangle> triangles;  // in the order of the leaves
    std::vector<MirrorInstance> instances;  // by DrawList::instances
};
// `sky` is that of the state. Mirrors are the glossy triangles that stand still while the shutter is open.
MirrorScene build_mirrors(const SceneState& state, const DrawList& list, const SkyLights& sky);

// Upper bounds of the sizes above, without building anything. Zero without a light that would use mirrors, as above. `sky` may
// lack the table of an environment map.
struct MirrorCounts {
    std::uint64_t triangles = 0, nodes = 0;
};
MirrorCounts count_mirrors(const SceneState& state, const DrawList& list, const SkyLights& sky);

}  // namespace sora::scene
