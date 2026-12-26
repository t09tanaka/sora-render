// glTF 2.0 (.glb and .gltf) input without third-party code: triangle meshes, the factors of the PBR
// materials, the node hierarchy, skins, one animation and one perspective camera. Textures, morph
// targets and punctual lights are not read; the only lights are emissive surfaces.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/scene.hpp"
#include "core/skinning.hpp"

namespace sora::io {

struct GltfSkinned {
    scene::Handle<scene::Mesh> handle;
    anim::SkinMesh mesh;
    anim::Skin skin;
    bool animated = false;
    // The triangles as they are in the file, if the animation may turn some of them inside out; else empty.
    std::vector<std::uint32_t> indices;
};

struct GltfNodeInstance {
    scene::Handle<scene::Instance> handle;
    std::uint32_t node = 0;
    scene::Handle<scene::MaterialDesc> material;
    // The mesh and its mirror image, with the winding turned, if the animation may mirror the node.
    std::optional<std::array<scene::Handle<scene::Mesh>, 2>> sides;
};

// What the animation needs from the file. Skeleton::joints has one entry for every node, in file order.
struct GltfData {
    anim::Skeleton skeleton;
    std::vector<GltfSkinned> skinned;
    std::vector<GltfNodeInstance> moving;  // rigid instances below an animated node
    std::optional<std::uint32_t> camera_node;
    bool camera_animated = false;
    scene::Camera camera;  // at t = 0; framed around the geometry if the file has none
    std::vector<std::string> warnings;  // what was left out or filled in
};

struct GltfScene {
    // Committed at t = 0. evaluate(t) yields set_points, set_transform and set_camera for whatever moves, and
    // set_mesh or set_instance for what the animation may turn inside out.
    scene::Program program;
    std::shared_ptr<const GltfData> data;

    scene::Camera camera_at(float time_sec) const;
};

// Throws std::runtime_error for unreadable, malformed or unsupported files.
GltfScene load_gltf(const std::string& path);

}  // namespace sora::io
