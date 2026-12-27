// Real edges are never perfectly sharp, and the narrow highlight along them is what makes an object look solid.
#pragma once

#include "core/scene.hpp"

namespace sora::scene {

// The mesh with one flat strip along every edge whose faces meet at more than `min_angle_deg`, and a small face where
// three or more of them meet: a cube grows from 12 to 44 triangles. The strips start `width` away from the edge on either
// side, less where a face has no room for that. They are shaded as if they were round, from the normal of one face to that
// of the other; faces keep their look. Textures go on across the strips.
//
// Corners at the same position count as one. Edges that do not lie between exactly two triangles stay as they are. The
// result always has normals, unless nothing is to be done.
Mesh bevel_mesh(const Mesh& mesh, float width, float min_angle_deg = 30.0f);

}  // namespace sora::scene
