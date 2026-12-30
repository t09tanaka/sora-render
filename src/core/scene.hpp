// Scene IR: generational handles, attribute-level dirty bits and transactional deltas.
//
// A SceneSession owns the current state. commit() applies a SceneDelta atomically and returns
// an immutable Snapshot; geometry is shared between snapshots, so a transform-only commit never
// touches vertex data on either side of the backend boundary.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <variant>
#include <vector>

#include "sora/shared/lights.h"
#include "sora/shared/shutter.h"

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
    Texture = 1u << 5,  // or the environment map or the sun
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
    std::vector<Vec2> uvs = {};          // empty, which means (0, 0) everywhere, or one per position
};

void validate(const Mesh& mesh);

inline constexpr std::uint32_t kMaxTextureSide = 16384;

// An image with row 0 at the top, in exactly one of three forms: linear values, sRGB-encoded colours with a linear
// alpha, which are decoded before they are interpolated, or linear values in 1 / 255. RGBA, not premultiplied.
struct TextureDesc {
    std::uint32_t width = 0, height = 0;
    std::vector<float> linear;
    std::vector<std::uint8_t> srgb8;
    std::vector<std::uint8_t> unorm8 = {};
};
// The same image in a quarter of the memory, if its linear values are all multiples of 1 / 255.
TextureDesc compact(TextureDesc texture);
std::vector<Texel> texels(const TextureDesc& texture);
// Normal map of a surface whose height is the red channel, where one stands for `scale` texels. Repeats, like textures.
TextureDesc normals_from_height(const TextureDesc& height, float scale);

// Sky from closed formulas, as an environment map: a gradient with a glow around the sun, or, as `overcast` goes to
// one, the CIE standard overcast sky, which is three times brighter at the zenith than at the horizon.
struct SkyDesc {
    Vec3 zenith{0.10f, 0.22f, 0.55f};
    Vec3 horizon{0.55f, 0.65f, 0.80f};
    Vec3 ground{0.08f, 0.07f, 0.06f};
    Vec3 sun_direction{0.4f, 0.5f, -0.6f};  // towards the sun
    Vec3 sun_glow{1.0f, 0.85f, 0.6f};       // peak of the glow; the disc itself belongs to a light
    float overcast = 0.0f;
};
TextureDesc make_sky(const SkyDesc& sky, std::uint32_t width = 512, std::uint32_t height = 256);

// The backdrop of a studio, as an environment map: one colour turns into another between two elevations, evenly with the
// height of the direction (the sine of the elevation), and goes on unchanged beyond them.
struct GradientDesc {
    Vec3 top{1, 1, 1}, bottom{0, 0, 0};
    float from_deg = -90.0f, to_deg = 90.0f;  // elevations of `bottom` and `top`; 0 is the horizon
};
TextureDesc make_gradient(const GradientDesc& gradient);

using MaterialDesc = sora::Material;
MaterialDesc make_material(Vec3 base_color, float roughness = 0.5f, float metallic = 0.0f,
                           float specular = 1.0f, float ior = 1.5f);
MaterialDesc make_emitter(Vec3 radiance);
// Smooth glass or water; `absorption` colours the inside. Its mesh has to be closed.
MaterialDesc make_glass(float ior = 1.5f, Vec3 absorption = {0, 0, 0});

// New values for some of what a material has.
struct MaterialEdit {
    std::optional<Vec3> base_color = {}, emission = {};
    std::optional<float> opacity = {};
};
// What of a material is going to change from frame to frame. The fast mode starts anew when a scene has holes or lamps for
// the first time, so it is told about those to come.
struct MaterialChanges {
    bool opacity = false, emission = false;
    friend bool operator==(const MaterialChanges&, const MaterialChanges&) = default;
};

using FogDesc = sora::Fog;

// The sun as a disc of uniform radiance, infinitely far away. A white surface that faces it reflects its radiance times
// (angular_diameter_deg / 114.6)^2, about 4 for the default.
struct SunDesc {
    Vec3 direction{0.4f, 0.5f, -0.6f};  // towards the sun, of any length
    float angular_diameter_deg = 0.53f;
    Vec3 radiance{2e5f, 1.9e5f, 1.7e5f};
    bool enabled = true;
    friend bool operator==(const SunDesc&, const SunDesc&) = default;
};

// Makes a lamp of an emissive material shine unevenly: its radiance is multiplied by all of these, which depend on the
// angle to the normal. The defaults change nothing.
struct SpotDesc {
    // Full angles of two cones: full brightness inside the first, darkness outside the second.
    float beam_angle_deg = 180.0f;
    float falloff_angle_deg = 180.0f;
    // Values from 0 to 1 at evenly spaced angles from 0 to 90 degrees: none, or 2 to kMaxSpotCurve.
    std::vector<float> curve = {};
    // Parallel bars in front of the lamp, like a blind. On a wall at distance one, a slit and a bar together are
    // `gobo_period` wide, zero for no bars, and the middle of a slit is straight ahead.
    float gobo_period = 0.0f;
    float gobo_open = 0.5f;       // share of the slits, between 0 and 1
    float gobo_softness = 0.0f;   // of the edges, 0 to 1
    float gobo_angle_deg = 0.0f;  // the bars follow each other along the x axis of the instance, turned by this
    friend bool operator==(const SpotDesc&, const SpotDesc&) = default;
};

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
Affine rotation_z(float radians);
Affine operator*(const Affine& a, const Affine& b);  // applies b first
MotionTransform still(const Affine& m);

struct Instance {
    Handle<Mesh> mesh;
    Handle<MaterialDesc> material;
    MotionTransform transform = still(identity());
    bool visible = true;
    friend bool operator==(const Instance&, const Instance&) = default;
};

// Is there anything of it to be drawn? A transform that flattens it, such as a scale of zero, has no inverse, which rays
// need, and leaves nothing to be seen. If either key does that, the instance is left out like one that is not visible.
bool is_drawn(const Instance& instance);

struct CameraPose {
    Vec3 position, target, up;
    friend bool operator==(const CameraPose&, const CameraPose&) = default;
};

struct Camera {
    Vec3 position{0, 0, 5};
    Vec3 target{0, 0, 0};
    Vec3 up{0, 1, 0};
    float vfov_deg = 40.0f;
    // Thin lens. Without an aperture the camera is a pinhole, sharp everywhere.
    float aperture_radius = 0.0f;  // in scene units
    float f_stop = 0.0f;           // if positive, decides the radius instead, scene units in metres
    float focus_distance = 0.0f;   // along the view; 0 for the distance of the target
    std::uint32_t aperture_blades = 0;  // 0 for a round aperture, else 5 to 9
    // Sensor gate. The default is full frame, 36 x 24 mm; only its height matters.
    float sensor_height_mm = 24.0f;
    float focal_length_mm = 0.0f;  // if positive, decides the field of view instead of vfov_deg
    // Cinema lens, see LensOptics. The defaults change nothing.
    float anamorphic_squeeze = 1.0f;  // 1 to 4; the picture is the desqueezed one, its view follows its aspect ratio
    float catseye = 0.0f;             // 0 to 1
    float distortion_k1 = 0.0f;       // -0.3 to 0.3
    float distortion_k2 = 0.0f;       // -0.1 to 0.1
    float breathing = 0.0f;           // 0 to 1: how much focusing near narrows the view; 1 as a simple lens
    // Motion blur. In the time of one frame the camera moves from its pose to `end`, if there is one: in a straight line
    // and turning at a constant rate. The shutter is open from `shutter_open` to `shutter_close`, shares of that time
    // from 0 to 1; 0 to 0.5 is the 180 degree shutter of film. The transforms of instances have their own two keys, which
    // are those at shutter open and shutter close whatever these numbers are.
    std::optional<CameraPose> end = {};
    float shutter_open = 0.0f;
    float shutter_close = 0.0f;
};
CameraPose pose_of(const Camera& camera);
// The still camera `time` frames after the pose of `camera`. At time zero, or without another pose at the end, that is the
// pose of `camera` to the bit.
Camera camera_at(const Camera& camera, float time);
// The same camera with the part [from, to] of its shutter interval, where 0 is shutter open and 1 shutter close.
Camera shutter_part(const Camera& camera, float from, float to);
// The same ascending cuts with at most `parts` parts between them: the shortest ones are joined with a neighbour.
std::vector<float> fewer_cuts(std::vector<float> cuts, std::size_t parts);
// Relative to camera_at(camera, camera.shutter_open). All zero for a camera that stands still. What `breathing` makes of
// a changing focus within the interval is left out.
CameraMotion camera_motion(const Camera& camera);
// Tangent of half the vertical field of view of the lens, from the focal length if there is one, and of the picture,
// which breathing makes narrower.
float half_height_tan(const Camera& camera);
float framing_tan(const Camera& camera);
LensOptics camera_optics(const Camera& camera);
// The camera in an operator's hand at frame `frame` of 24 per second: pan, tilt and roll by low-frequency noise
// with a 1/f spectrum, up to half a degree (roll a quarter) at strength 1, from 0 to 4. The same for the same
// frame; strength 0 returns the camera as it is. `later` is added to the frame, for times in between.
Camera handheld_camera(const Camera& camera, float strength, std::uint32_t frame, float later = 0.0f);
// Throws std::invalid_argument for a camera that has no image. Every backend gets its camera from camera_basis(), which
// checks it too.
void validate(const Camera& camera);
CameraBasis camera_basis(const Camera& camera, std::uint32_t width, std::uint32_t height);
// The camera must be valid.
Lens camera_lens(const Camera& camera);

// A batch of edits. Handles come from SceneSession::reserve_*().
class SceneDelta {
public:
    // Creates the object, or replaces it (marking Topology for meshes, unless their triangles are the same as before).
    SceneDelta& set_mesh(Handle<Mesh> h, Mesh mesh);
    SceneDelta& set_material(Handle<MaterialDesc> h, MaterialDesc material);
    // Materials refer to a texture by the index of its handle.
    SceneDelta& set_texture(Handle<TextureDesc> h, TextureDesc texture);
    // The same, of an image that others hold as well.
    SceneDelta& share_texture(Handle<TextureDesc> h, std::shared_ptr<const TextureDesc> texture);
    SceneDelta& set_instance(Handle<Instance> h, Instance instance);
    // Attribute edits; the target must already exist.
    SceneDelta& set_points(Handle<Mesh> h, std::vector<Vec3> positions, std::vector<Vec3> normals = {});
    SceneDelta& set_transform(Handle<Instance> h, MotionTransform transform);
    SceneDelta& set_visible(Handle<Instance> h, bool visible);
    SceneDelta& edit_material(Handle<MaterialDesc> h, MaterialEdit edit);
    SceneDelta& remove_instance(Handle<Instance> h);
    SceneDelta& remove_mesh(Handle<Mesh> h);
    SceneDelta& set_camera(Camera camera);
    SceneDelta& set_environment(Vec3 radiance);
    // Equirectangular; added to the uniform environment.
    SceneDelta& set_environment_map(TextureDesc map);
    SceneDelta& share_environment_map(std::shared_ptr<const TextureDesc> map);
    SceneDelta& remove_environment_map();
    SceneDelta& set_fog(FogDesc fog);
    // Shines on top of the environment. A scene has no sun until it gets one.
    SceneDelta& set_sun(SunDesc sun);
    // Belongs to the material from now on, whatever else is changed about it. A default SpotDesc takes it away.
    SceneDelta& set_spot(Handle<MaterialDesc> h, SpotDesc spot);
    // Whether the camera sees what is made of the material. If not, its rays go straight on until they meet something else.
    // To all rays after that it is there as before: it shines, throws shadows and shows in mirrors and through glass.
    // Belongs to the material like a spot; true for new ones.
    SceneDelta& set_camera_visible(Handle<MaterialDesc> h, bool visible);
    // Belongs to the material likewise.
    SceneDelta& expect_changes(Handle<MaterialDesc> h, MaterialChanges changes);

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
    struct SetTexture { Handle<TextureDesc> h; std::shared_ptr<const TextureDesc> value; };
    struct SetEnvironmentMap { std::shared_ptr<const TextureDesc> value; };
    struct SetFog { FogDesc value; };
    struct SetSun { SunDesc value; };
    struct SetSpot { Handle<MaterialDesc> h; SpotDesc value; };
    struct SetCameraVisible { Handle<MaterialDesc> h; bool value; };
    struct EditMaterial { Handle<MaterialDesc> h; MaterialEdit value; };
    struct ExpectChanges { Handle<MaterialDesc> h; MaterialChanges value; };
    using Op = std::variant<SetMesh, SetMaterial, SetInstance, SetPoints, SetTransform, SetVisible,
                            RemoveInstance, RemoveMesh, SetCamera, SetEnvironment, SetTexture, SetEnvironmentMap,
                            SetFog, SetSun, SetSpot, SetCameraVisible, EditMaterial, ExpectChanges>;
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

struct TextureState {
    std::shared_ptr<const TextureDesc> data;  // images never change, so equal pointers mean equal images
    bool translucent = false;                 // is any alpha below one?
    float mean = 1.0f;                        // luminance of all texels
    friend bool operator==(const TextureState&, const TextureState&) = default;
};

struct SceneState {
    std::vector<Slot<MeshState>> meshes;
    std::vector<Slot<MaterialDesc>> materials;
    std::vector<Slot<Instance>> instances;
    Camera camera;
    Vec3 environment{0, 0, 0};
    std::vector<Slot<TextureState>> textures;
    std::shared_ptr<const TextureDesc> environment_map;  // or null
    FogDesc fog{};
    SunDesc sun{.enabled = false};
    std::map<std::uint32_t, SpotDesc> spots;  // by the index of the material
    std::set<std::uint32_t> hidden_from_camera;  // likewise
    std::map<std::uint32_t, MaterialChanges> changing;  // likewise
};

// May rays pass through a surface of this material as if it were not there, see coverage()?
bool has_holes(const SceneState& state, const MaterialDesc& material);

// kFeature* bits of everything that is drawn.
std::uint32_t features(const SceneState& state);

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
    Handle<TextureDesc> reserve_texture();

    // Throws std::invalid_argument and leaves the session unchanged if any edit is invalid
    // (stale handle, malformed mesh, dangling reference).
    Snapshot commit(const SceneDelta& delta);
    const Snapshot& current() const { return current_; }

private:
    static std::atomic<std::uint64_t> next_version_;  // of all sessions; zero means none

    Snapshot current_;
    std::uint32_t reserved_meshes_ = 0, reserved_materials_ = 0, reserved_instances_ = 0, reserved_textures_ = 0;
};

// A scene plus its animation: evaluate(t) is a pure function of time.
struct Program {
    SceneSession session;
    std::function<SceneDelta(float t)> evaluate;
};

// Flattened, backend-neutral view of what a snapshot renders. Instances that are not drawn are dropped.
struct DrawInstance {
    std::uint32_t mesh;      // slot index
    std::uint32_t material;  // slot index
    std::uint32_t first_light;  // index of primitive 0 in DrawList::lights, or kNoLight
    MotionTransform transform;
    std::uint32_t slot;  // of the instance in the state
    bool camera_visible = true;
};
struct DrawList {
    std::vector<DrawInstance> instances;
    std::vector<LightItem> lights;  // `instance` indexes `instances`
    double light_power = 0.0;       // sum of area times luminance
};
DrawList build_draw_list(const SceneState& state);

std::vector<AliasEntry> build_alias_table(const std::vector<LightItem>& lights);
std::vector<AliasEntry> build_alias_table(const std::vector<double>& weights);

// Tables that choose a direction by the brightness of an environment map.
struct SkyTable {
    std::vector<SkyTexel> entries;  // see SkyTexel
    double integral = 0.0;          // luminance over the whole sphere
};
SkyTable build_sky_table(const TextureDesc& map);
// `table` is that of the state's environment map; without one it is not used.
SkyLights build_sky_lights(const SceneState& state, const DrawList& list, const SkyTable& table);
// One per material slot.
std::vector<EmissionProfile> build_emission_profiles(const SceneState& state);

}  // namespace sora::scene
