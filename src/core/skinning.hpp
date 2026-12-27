// Skeletal animation: a node hierarchy, keyframe channels and linear blend skinning on the CPU.
// The results are plain position and normal arrays, ready for SceneDelta::set_points().
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "core/scene.hpp"

namespace sora::anim {

// Rotation as a unit quaternion (x, y, z, w), the order of glTF.
struct Quat {
    float x = 0, y = 0, z = 0, w = 1;
};
// Normalised; spherical interpolation along the shorter arc.
Quat normalize(Quat q);
Quat slerp(Quat a, Quat b, float t);

struct Trs {
    Vec3 translation{0, 0, 0};
    Quat rotation;
    Vec3 scale{1, 1, 1};
};
Affine to_affine(const Trs& trs);

// A node of the hierarchy. Joints are nodes too, and so are the plain nodes above them.
struct Joint {
    std::int32_t parent = -1;  // index into Skeleton::joints, or -1; need not come before this joint
    Affine inverse_bind_matrix = scene::identity();  // used by the skin that lists this joint
    Trs rest;
    Affine rest_matrix = scene::identity();  // used instead of `rest` if `has_matrix`
    bool has_matrix = false;                 // such a node cannot be animated
};

enum class Path { Translation, Rotation, Scale };
enum class Interpolation { Linear, Step, CubicSpline };

struct AnimationChannel {
    std::uint32_t joint = 0;
    Path path = Path::Translation;
    Interpolation interpolation = Interpolation::Linear;
    std::vector<float> times;  // seconds, ascending
    // 3 floats per key, or 4 for rotations. CubicSpline has in-tangent, value and out-tangent for every key.
    std::vector<float> values;
};

struct Skeleton {
    std::vector<Joint> joints;
    std::vector<AnimationChannel> channels;
};

// Throws std::invalid_argument for a broken hierarchy (bad index, cycle) or malformed channels.
void validate(const Skeleton& skeleton);
// World matrix of every joint at `time_sec`. Times outside a channel's keys hold the first or last one.
std::vector<Affine> evaluate_pose(const Skeleton& skeleton, float time_sec);
// The same, but Step channels show what they hold at `step_sec`. They jump instead of moving, so both ends of a motion
// have to agree about them.
std::vector<Affine> evaluate_pose(const Skeleton& skeleton, float time_sec, float step_sec);

struct SkinMesh {
    std::vector<Vec3> rest_positions;
    std::vector<Vec3> rest_normals;  // empty, or one per position
    std::vector<std::array<std::uint16_t, 4>> joints;  // indices into Skin::joints
    std::vector<std::array<float, 4>> weights;         // need not add up to one
};

// The joints that one skinned mesh refers to. A node may serve several skins with different bind matrices.
struct Skin {
    std::vector<std::uint32_t> joints;          // indices into Skeleton::joints
    std::vector<Affine> inverse_bind_matrices;  // empty: those of the joints
};

struct SkinnedPoints {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<std::uint8_t> mirrored;  // one per vertex: did its joints turn it inside out?
};
// The triangles `indices` with the winding of those turned around that have been mirrored, so that their front stays
// the front. The corners of a triangle vote if they disagree.
std::vector<std::uint32_t> front_faces(std::vector<std::uint32_t> indices, const std::vector<std::uint8_t>& mirrored);

// Throws std::invalid_argument if the arrays do not match or a joint index is out of range.
void validate(const SkinMesh& mesh, const Skin& skin, const Skeleton& skeleton);
// Linear blend skinning with the world matrices of evaluate_pose(). Vertices without weight stay at rest.
SkinnedPoints skin_points(const SkinMesh& mesh, const Skin& skin, const Skeleton& skeleton,
                          const std::vector<Affine>& world);
// evaluate_pose() and skin_points() in one step, for a single mesh.
SkinnedPoints evaluate_skin(const SkinMesh& mesh, const Skin& skin, const Skeleton& skeleton, float time_sec);

}  // namespace sora::anim
