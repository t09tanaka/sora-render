// Wavefront OBJ geometry and its MTL material libraries.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "core/scene.hpp"

namespace sora::io {

struct ObjMaterial {
    scene::MaterialDesc values;  // without textures
    // Paths of images, empty for none.
    std::string base_color_map, opacity_map, roughness_map, metallic_map, emission_map;
    std::string normal_map, bump_map;  // the latter may hold heights instead of directions
};

struct ObjFile {
    struct Part {
        std::string material;  // empty if the file names none
        scene::Mesh mesh;
    };
    std::vector<Part> parts;  // one per material, in the order of their first use
    std::map<std::string, ObjMaterial> materials;
};

// Reads positions, normals, texture coordinates, faces and materials. Faces with more than three corners must be convex.
// A part keeps its normals only if every corner has a usable one. Throws std::runtime_error naming file and line.
ObjFile load_obj(const std::string& path);

}  // namespace sora::io
