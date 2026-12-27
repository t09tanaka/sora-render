// Scene files as sora-cli needs them: the scene, and what else the file says. Format: docs/SCENE_FILE.md.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "io/gltf_loader.hpp"
#include "io/io.hpp"

namespace sora::io {

struct SceneFile {
    // Its `data` is null unless the file has a "gltf" key. Otherwise the program holds the glTF file and everything that
    // the scene file adds to it, and evaluate() moves the former.
    GltfScene scene;
    // The camera is that of the scene file. False only if it leaves the camera to the glTF file.
    bool own_camera = true;
    LookSettings look;
    std::vector<std::string> warnings;  // of the glTF file, and about materials that change nothing
};
// Throws as load_scene() does.
SceneFile load_scene_file(const std::string& path);

}  // namespace sora::io
