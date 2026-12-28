// What can be said about a scene before it is rendered: defects of its meshes, where its subject ends up on
// the screen, and views of it from all sides. None of this changes an image.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "core/scene.hpp"

namespace sora::scene {

struct LintIssue {
    std::string code;
    bool fatal = false;  // --strict refuses such a scene
    std::uint32_t mesh = 0;  // slot
    std::uint64_t count = 0;
};
// Looks at the meshes that visible instances draw, each once, and at the scales of those instances. Empty if all
// is well. Open edges are no defect of a flat mesh, which is meant to be a sheet.
std::vector<LintIssue> lint(const SceneState& state);

struct Bounds {
    Vec3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    bool empty() const { return lo.x > hi.x; }
};
// Slots of the instances that a picture of `camera` is about: the visible ones that are not lamps and not scenery.
// Scenery is what is flat (a floor, wall or card), surrounds the camera, as a room does, or is a thin slab that
// reaches behind it. What lies behind the camera altogether is left out if something else is in front. If nothing
// remains, flat ones count as well, and if there are still none, every visible instance does.
std::vector<std::uint32_t> subject_instances(const SceneState& state, const Camera& camera);
Bounds bounds_of(const SceneState& state, const std::vector<std::uint32_t>& instances);

// A name that a file gives the instance in `slot`. An instance may have several, or none.
struct InstanceName {
    std::uint32_t slot = 0;
    std::string name;
};

struct FrameRules {
    std::array<float, 4> safe{0.05f, 0.05f, 0.95f, 0.95f};  // left, bottom, right, top; 0,0 is the bottom left
    float min_fill = 0.15f;                                 // of the area of the picture
};
struct Framing {
    std::array<float, 4> bbox{};  // min x, min y, max x, max y of the subject, in the same coordinates
    float fill = 0.0f;            // share of the picture that the part of the box on the screen covers
    bool left = false, bottom = false, right = false, top = false;  // reaches beyond the safe area
    bool behind = false;          // nothing of the subject is in front of the camera
    bool near_clipped = false;    // some of it is not
    bool ok = false;
};
// The subject through the camera of `state`, without regard to what hides what, or to lens distortion. The subject
// is the visible ones of `chosen`, whatever they look like, or if that is empty those of subject_instances().
Framing check_framing(const SceneState& state, std::uint32_t width, std::uint32_t height, const FrameRules& rules,
                      std::span<const std::uint32_t> chosen = {});

struct View {
    const char* label;
    Camera camera;
    // Flat instances between the camera and the subject, which would hide it, such as the back wall seen from behind.
    std::vector<std::uint32_t> hidden;
};
// Front, left, back, top and 45 degrees, each fitted to the subject, and then the camera of `state` as it is.
// `chosen` is that of check_framing().
std::array<View, 6> review_views(const SceneState& state, float aspect, std::span<const std::uint32_t> chosen = {});

}  // namespace sora::scene
