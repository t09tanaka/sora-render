// glTF 2.0 (.glb and .gltf) input without third-party code: triangle meshes, PBR materials with their textures (on
// macOS), the node hierarchy, skins, morph targets, the visibility of nodes, one animation that may
// also change the base colour, alpha and emission of materials, one perspective camera and
// punctual lights, of which one directional light becomes the sun and the others small lamps. Occlusion maps are not read.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/review.hpp"
#include "core/scene.hpp"
#include "core/scene_builder.hpp"
#include "core/skinning.hpp"
#include "hal/render_backend.hpp"

namespace sora::io {

// The keys of the weights or of the visibility of a node.
struct GltfTrack {
    std::uint32_t node = 0;
    anim::Track track;
};

// The morph targets of a primitive as one node draws it. Only what an animation moves has any; other weights are part of
// the mesh from the start.
struct GltfMorph {
    std::vector<anim::MorphTarget> targets;
    std::size_t track = 0;  // of its weights in GltfData::weights
};

struct GltfSkinned {
    scene::Handle<scene::Mesh> handle;
    anim::SkinMesh mesh;
    anim::Skin skin;
    bool animated = false;
    // The triangles as they are in the file, if the animation may turn some of them inside out; else empty.
    std::vector<std::uint32_t> indices;
    std::vector<Vec2> uvs;  // likewise
    std::optional<GltfMorph> morph;  // comes before the joints
};

struct GltfMorphed {
    std::vector<scene::Handle<scene::Mesh>> handles;  // the mesh, or both of GltfNodeInstance::sides
    std::vector<Vec3> positions, normals;             // at rest
    GltfMorph morph;
};

struct GltfNodeInstance {
    scene::Handle<scene::Instance> handle;
    std::uint32_t node = 0;
    scene::Handle<scene::MaterialDesc> material;
    // The mesh and its mirror image, with the winding turned, if the animation may mirror the node.
    std::optional<std::array<scene::Handle<scene::Mesh>, 2>> sides;
    bool light = false;  // of KHR_lights_punctual, which the scale of the node does not concern
};

// What the animation changes about a material. The keys of an emission are those of its colour, its strength or both.
struct GltfMaterialTracks {
    std::uint32_t material = 0;  // in the file
    std::optional<anim::Track> color;  // base colour and alpha, 4 numbers per key
    std::optional<anim::Track> emissive, strength;
    scene::Handle<scene::MaterialDesc> handle{};
    Vec3 emissive_at_rest{0, 0, 0};
    float strength_at_rest = 1.0f;
    // What of this holds: the file or the scene around it may say otherwise.
    bool base_color = false, opacity = false, emission = false;
    // Whether any key has an alpha below one, and any an emission above zero.
    bool fades = false, shines = false;

    scene::MaterialEdit at(float time_sec) const;
    scene::MaterialChanges changes() const { return {opacity && fades, emission && shines}; }
};

// What the animation needs from the file. Skeleton::joints has one entry for every node, in file order.
struct GltfData {
    anim::Skeleton skeleton;
    std::vector<GltfSkinned> skinned;
    std::vector<GltfMorphed> morphed;  // without joints
    std::vector<GltfTrack> weights;
    std::vector<GltfTrack> visibility;  // steps between zero and one; hides everything below the node as well
    std::vector<std::pair<scene::Handle<scene::Instance>, std::uint32_t>> blinking;  // instances below such nodes, and theirs
    std::vector<GltfMaterialTracks> materials;
    std::vector<GltfNodeInstance> moving;  // rigid instances below an animated node
    std::optional<std::uint32_t> camera_node;
    bool camera_animated = false;
    scene::Camera camera;  // at t = 0; framed around the geometry if the file has none
    scene::SunDesc sun;                     // the directional light, if there is one
    std::optional<std::uint32_t> sun_node;  // that turns or switches it; empty if nothing does
    std::vector<std::string> warnings;  // what was left out or filled in
    std::vector<scene::InstanceName> names;  // of the node and of the mesh of what the file draws

    bool moves() const { return !skeleton.channels.empty() || !weights.empty() || !visibility.empty(); }
    bool animated() const { return moves() || !materials.empty(); }
    bool lamps_change() const;  // may something shine later on that is dark now?
    bool deforms() const;  // do the points of any mesh move?
};

inline constexpr std::uint32_t kMaxShutterSteps = 64;
inline constexpr float kMaxTurnDeg = 5.0f;

struct GltfScene {
    // Committed at t = 0. evaluate(t) yields set_points, set_transform, set_visible and set_camera for
    // whatever changes, and set_mesh or set_instance for what the animation may turn inside out.
    scene::Program program;
    std::shared_ptr<const GltfData> data;

    scene::Camera camera_at(float time_sec) const;
    // Like evaluate(), for a shutter that is open from `open_sec` to `close_sec`: rigid parts move from one pose to the
    // other, skinned and morphed points stand still at the time in the middle. Equal times are evaluate() at that time.
    // The camera is camera_between(). What jumps at a key (STEP) stands still where it is in the middle, so an interval
    // must not reach across such a key if both sides of it are to be seen: see shutter_cuts().
    scene::SceneDelta evaluate_between(float open_sec, float close_sec) const;
    // The camera at `open_sec`, on its way to where it is at `close_sec` with a shutter that is open from 0 to 1.
    scene::Camera camera_between(float open_sec, float close_sec) const;
    // Where to cut that interval, for render_in_steps(): ascending shares of it, from 0 to 1. There is a cut at every
    // key at which something jumps. In between nothing turns by more than kMaxTurnDeg within a part, however unevenly it
    // turns, and skinned or morphed points that move have at least `skin_steps` parts in all. A matrix that is interpolated over a
    // larger angle visibly shrinks things on the way. Never more than kMaxShutterSteps parts, whatever that takes.
    std::vector<float> shutter_cuts(float open_sec, float close_sec, std::uint32_t skin_steps) const;
    // The number of parts of equal length that keep the same limits, jumps aside. With uneven motion that is more.
    std::uint32_t shutter_steps(float open_sec, float close_sec, std::uint32_t skin_steps) const;
};

// Throws std::runtime_error for unreadable, malformed or unsupported files.
GltfScene load_gltf(const std::string& path);
// What its animation asks of the memory of a backend.
hal::MemoryDemand memory_demand(const GltfScene& gltf);

// A material that something in the file is drawn with. Names need not be unique, and may be missing.
struct GltfMaterialSlot {
    std::string name;
    scene::Handle<scene::MaterialDesc> handle;
    scene::MaterialDesc values;
};
struct GltfPart {
    std::shared_ptr<GltfData> data;
    std::vector<GltfMaterialSlot> materials;
};
// Adds what the file draws to a scene that is still being built, without any light of its own accord. The animation only
// refers to materials by their handles, so whatever `builder` makes of a material later on holds at all times. With
// `own_camera` the scene has a camera already: that of the file is not read and does not move it.
GltfPart add_gltf(scene::Builder& builder, const std::string& path, bool own_camera);
// Program::evaluate() for such a scene.
std::function<scene::SceneDelta(float)> gltf_animation(std::shared_ptr<const GltfData> data);
// Lights a scene without an emissive surface or a sun by a uniform environment, and says so.
void light_if_dark(scene::SceneSession& session, std::vector<std::string>& warnings);

}  // namespace sora::io
