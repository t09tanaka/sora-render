// Scene IR: generational handles, attribute-level dirty bits and transactional deltas.
//
// A SceneSession owns the current state. commit() applies a SceneDelta atomically and returns
// an immutable Snapshot; geometry is shared between snapshots, so a transform-only commit never
// touches vertex data on either side of the backend boundary.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

#include "sora/shared/wave_types.h"

namespace sora::scene {

template <class T>
struct Handle {
    std::uint32_t index = UINT32_MAX;
    std::uint32_t generation = 0;
    friend bool operator==(const Handle&, const Handle&) = default;
};

enum class DirtyBits : std::uint32_t {
    None = 0,
    Topology = 1u << 0,
    Points = 1u << 1,
    Transform = 1u << 2,
    Material = 1u << 3,
    Visibility = 1u << 4,
};
constexpr DirtyBits operator|(DirtyBits a, DirtyBits b) {
    return static_cast<DirtyBits>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}
constexpr DirtyBits& operator|=(DirtyBits& a, DirtyBits b) { return a = a | b; }
constexpr bool has(DirtyBits set, DirtyBits bit) {
    return (static_cast<std::uint32_t>(set) & static_cast<std::uint32_t>(bit)) != 0;
}

struct Mesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;           // empty, or one per position
    std::vector<std::uint32_t> indices;  // three per triangle, counter-clockwise front faces
};

using MaterialDesc = sora::Material;
MaterialDesc make_material(Vec3 base_color, float roughness = 0.5f, float metallic = 0.0f,
                           float specular = 1.0f, float ior = 1.5f);
MaterialDesc make_emitter(Vec3 radiance);

// Object-to-world transform at shutter open and close, interpolated linearly in between.
struct MotionTransform {
    Affine open;
    Affine close;
    friend bool operator==(const MotionTransform&, const MotionTransform&) = default;
};
Affine identity();
Affine translation(Vec3 t);
Affine scaling(Vec3 s);
Affine rotation_x(float radians);
Affine rotation_y(float radians);
Affine operator*(const Affine& a, const Affine& b);  // applies b first
MotionTransform still(const Affine& m);

struct Instance {
    Handle<Mesh> mesh;
    Handle<MaterialDesc> material;
    MotionTransform transform = still(identity());
    bool visible = true;
    friend bool operator==(const Instance&, const Instance&) = default;
};

struct Camera {
    Vec3 position{0, 0, 5};
    Vec3 target{0, 0, 0};
    Vec3 up{0, 1, 0};
    float vfov_deg = 40.0f;
};
CameraBasis camera_basis(const Camera& camera, std::uint32_t width, std::uint32_t height);

// A batch of edits. Handles come from SceneSession::reserve_*().
class SceneDelta {
public:
    // Creates the object, or replaces it (marking Topology for meshes).
    SceneDelta& set_mesh(Handle<Mesh> h, Mesh mesh);
    SceneDelta& set_material(Handle<MaterialDesc> h, MaterialDesc material);
    SceneDelta& set_instance(Handle<Instance> h, Instance instance);
    // Attribute edits; the target must already exist.
    SceneDelta& set_points(Handle<Mesh> h, std::vector<Vec3> positions, std::vector<Vec3> normals = {});
    SceneDelta& set_transform(Handle<Instance> h, MotionTransform transform);
    SceneDelta& set_visible(Handle<Instance> h, bool visible);
    SceneDelta& remove_instance(Handle<Instance> h);
    SceneDelta& remove_mesh(Handle<Mesh> h);
    SceneDelta& set_camera(Camera camera);
    SceneDelta& set_environment(Vec3 radiance);

private:
    friend class SceneSession;
    struct SetMesh { Handle<Mesh> h; std::shared_ptr<const Mesh> value; };
    struct SetMaterial { Handle<MaterialDesc> h; MaterialDesc value; };
    struct SetInstance { Handle<Instance> h; Instance value; };
    struct SetPoints { Handle<Mesh> h; std::vector<Vec3> positions, normals; };
    struct SetTransform { Handle<Instance> h; MotionTransform value; };
    struct SetVisible { Handle<Instance> h; bool value; };
    struct RemoveInstance { Handle<Instance> h; };
    struct RemoveMesh { Handle<Mesh> h; };
    struct SetCamera { Camera value; };
    struct SetEnvironment { Vec3 value; };
    using Op = std::variant<SetMesh, SetMaterial, SetInstance, SetPoints, SetTransform, SetVisible,
                            RemoveInstance, RemoveMesh, SetCamera, SetEnvironment>;
    std::vector<Op> ops_;
};

// `generation` is bumped when a slot is freed; an unset value means reserved or free.
template <class T>
struct Slot {
    std::uint32_t generation = 1;
    std::optional<T> value;
    friend bool operator==(const Slot&, const Slot&) = default;
};

struct MeshState {
    std::shared_ptr<const Mesh> data;
    // Unique in the whole process, so that a backend that serves one session after another never takes the
    // mesh of one for that of another.
    std::uint64_t topology_version = 0;
    std::uint64_t points_version = 0;
    friend bool operator==(const MeshState&, const MeshState&) = default;
};

struct SceneState {
    std::vector<Slot<MeshState>> meshes;
    std::vector<Slot<MaterialDesc>> materials;
    std::vector<Slot<Instance>> instances;
    Camera camera;
    Vec3 environment{0, 0, 0};
};

// Do two states of a session look the same from every camera, however they came about?
bool same_world(const SceneState& a, const SceneState& b);
// Does at least every light shine the same? Shadows and reflected light may still differ.
bool same_lighting(const SceneState& a, const SceneState& b);
// Can every light sample that `b` may choose also have been chosen in `a`? Only then do weights between samples
// of both add up to one. True if no material and no shape of a light has changed, and no light moves while the
// shutter is open, when it is somewhere else for every path.
bool same_light_samples(const SceneState& a, const SceneState& b);

struct Snapshot {
    std::shared_ptr<const SceneState> state;
    std::uint64_t revision = 0;
    DirtyBits dirty = DirtyBits::None;  // what the commit that produced this snapshot changed
    std::shared_ptr<const SceneState> previous;  // the state that commit was applied to
};

// True when `next` draws the same geometry, materials and lights as the state a backend already
// holds, so that at most the camera or environment moved. `dirty` only describes the last commit, so
// that commit must have been applied to exactly the held state: not to a later one that was never
// uploaded, and not to another session's.
inline bool only_view_changed(const std::shared_ptr<const SceneState>& held, const Snapshot& next) {
    return held && (next.state == held || (next.previous == held && next.dirty == DirtyBits::None));
}

class SceneSession {
public:
    SceneSession();

    Handle<Mesh> reserve_mesh();
    Handle<MaterialDesc> reserve_material();
    Handle<Instance> reserve_instance();

    // Throws std::invalid_argument and leaves the session unchanged if any edit is invalid
    // (stale handle, malformed mesh, dangling reference).
    Snapshot commit(const SceneDelta& delta);
    const Snapshot& current() const { return current_; }

private:
    static std::atomic<std::uint64_t> next_version_;  // of all sessions; zero means none

    Snapshot current_;
    std::uint32_t reserved_meshes_ = 0, reserved_materials_ = 0, reserved_instances_ = 0;
};

// A scene plus its animation: evaluate(t) is a pure function of time.
struct Program {
    SceneSession session;
    std::function<SceneDelta(float t)> evaluate;
};

// Flattened, backend-neutral view of what a snapshot renders. Hidden instances are dropped.
struct DrawInstance {
    std::uint32_t mesh;      // slot index
    std::uint32_t material;  // slot index
    std::uint32_t first_light;  // index of primitive 0 in DrawList::lights, or kNoLight
    MotionTransform transform;
    std::uint32_t slot;  // of the instance in the state
};
struct DrawList {
    std::vector<DrawInstance> instances;
    std::vector<LightItem> lights;  // `instance` indexes `instances`
};
DrawList build_draw_list(const SceneState& state);

std::vector<AliasEntry> build_alias_table(const std::vector<LightItem>& lights);

}  // namespace sora::scene
