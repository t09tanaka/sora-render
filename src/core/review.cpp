#include "core/review.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <tuple>

#include "sora/shared/sampling.h"

namespace sora::scene {

namespace {

constexpr float kMinExtent = 1e-4f, kMaxExtent = 1e5f;
constexpr float kNear = 1e-3f;

bool all_finite(const std::vector<Vec3>& values) {
    return std::all_of(values.begin(), values.end(), [](Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); });
}

Vec3 face_normal(const Mesh& m, std::size_t i) {
    const Vec3 a = m.positions[m.indices[i]];
    return cross(m.positions[m.indices[i + 1]] - a, m.positions[m.indices[i + 2]] - a);  // twice the area long
}

bool degenerate(const Mesh& m, std::size_t i) {
    const Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]], c = m.positions[m.indices[i + 2]];
    const float longest = std::max({dot(b - a, b - a), dot(c - b, c - b), dot(a - c, a - c)});
    return !(length(face_normal(m, i)) > 1e-6f * longest);
}

void grow(Bounds& b, Vec3 p) {
    b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)};
    b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)};
}

// A triangle of the mesh that has an area, or the size of the index list.
std::size_t largest_face(const Mesh& m) {
    std::size_t best = m.indices.size();
    float area = 0.0f;
    for (std::size_t i = 0; i < m.indices.size(); i += 3)
        if (const float a = length(face_normal(m, i)); a > area) area = a, best = i;
    return best;
}

bool flat(const Mesh& m) {
    const std::size_t face = largest_face(m);
    if (face == m.indices.size()) return true;
    const Vec3 origin = m.positions[m.indices[face]], n = normalize(face_normal(m, face));
    Bounds box;
    for (Vec3 p : m.positions) grow(box, p);
    const float tolerance = 1e-4f * length(box.hi - box.lo);
    return std::all_of(m.positions.begin(), m.positions.end(),
                       [&](Vec3 p) { return std::abs(dot(p - origin, n)) <= tolerance; });
}

// Edges between positions rather than indices: corners are often split for their normals or uvs.
void lint_topology(const Mesh& m, const std::function<void(const char*, std::uint64_t)>& report) {
    std::map<std::tuple<float, float, float>, std::uint32_t> welded;
    std::vector<std::uint32_t> id(m.positions.size());
    for (std::size_t i = 0; i < m.positions.size(); ++i) {
        const Vec3 p = m.positions[i];
        id[i] = welded.try_emplace({p.x, p.y, p.z}, static_cast<std::uint32_t>(welded.size())).first->second;
    }
    // By the pair of corners: how often it is walked from the lower to the higher one, and the other way.
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::pair<std::uint32_t, std::uint32_t>> edges;
    double volume = 0.0;
    for (std::size_t i = 0; i < m.indices.size(); i += 3) {
        if (degenerate(m, i)) continue;
        for (std::size_t k = 0; k < 3; ++k) {
            const std::uint32_t a = id[m.indices[i + k]], b = id[m.indices[i + (k + 1) % 3]];
            auto& count = edges[std::minmax(a, b)];
            ++(a < b ? count.first : count.second);
        }
        volume += dot(m.positions[m.indices[i]], face_normal(m, i));
    }
    std::uint64_t open = 0, inconsistent = 0, shared_by_more = 0;
    for (const auto& [edge, count] : edges) {
        const std::uint32_t total = count.first + count.second;
        if (total == 1) ++open;
        else if (total == 2 && count.first != 1) ++inconsistent;
        else if (total > 2) ++shared_by_more;
    }
    const bool sheet = flat(m);
    if (open > 0 && !sheet) report("open_edges", open);
    if (inconsistent > 0) report("flipped_winding", inconsistent);
    if (open == 0 && inconsistent == 0 && shared_by_more == 0 && !sheet && volume < 0.0) report("inside_out", 1);
    if (!m.normals.empty()) {
        std::uint64_t against = 0;
        for (std::size_t i = 0; i < m.indices.size(); i += 3) {
            const Vec3 n = m.normals[m.indices[i]] + m.normals[m.indices[i + 1]] + m.normals[m.indices[i + 2]];
            if (!degenerate(m, i) && dot(n, face_normal(m, i)) < 0.0f) ++against;
        }
        if (against > 0) report("normals_against_winding", against);
    }
}

bool emits(const SceneState& s, const Instance& i) { return !is_black(s.materials[i.material.index].value->emission); }

const Mesh& mesh_of(const SceneState& s, const Instance& i) { return *s.meshes[i.mesh.index].value->data; }

std::vector<std::uint32_t> subject_of(const SceneState& state, const Camera& camera,
                                      std::span<const std::uint32_t> chosen) {
    if (chosen.empty()) return subject_instances(state, camera);
    std::vector<std::uint32_t> visible;
    for (std::uint32_t k : chosen)
        if (state.instances[k].value && is_drawn(*state.instances[k].value)) visible.push_back(k);
    return visible;
}

}  // namespace

std::vector<LintIssue> lint(const SceneState& state) {
    std::vector<LintIssue> issues;
    std::map<std::uint32_t, bool> meshes;  // drawn ones; true if a material with textures is on one
    for (const auto& slot : state.instances) {
        if (!slot.value || !slot.value->visible) continue;
        const Instance& instance = *slot.value;
        const MaterialDesc& m = *state.materials[instance.material.index].value;
        bool textured = false;
        for (std::uint32_t t : {m.base_color_tex, m.roughness_tex, m.metallic_tex, m.emission_tex, m.normal_tex}) {
            if (t == kNoTexture) continue;
            textured = true;
            if (t >= state.textures.size() || !state.textures[t].value)
                issues.push_back({"missing_texture", true, instance.mesh.index, 1});
        }
        meshes[instance.mesh.index] |= textured;

        const Mesh& mesh = mesh_of(state, instance);
        if (!all_finite(mesh.positions)) continue;  // said below
        const Affine& a = instance.transform.open;
        Bounds box;
        for (Vec3 p : mesh.positions) grow(box, transform_point(a, p));
        const float diagonal = length(box.hi - box.lo);
        const float thinnest = std::min({length(a.c0), length(a.c1), length(a.c2)});
        const float widest = std::max({length(a.c0), length(a.c1), length(a.c2)});
        if (!(diagonal >= kMinExtent && diagonal <= kMaxExtent && thinnest >= kMinExtent && widest <= kMaxExtent))
            issues.push_back({"extreme_scale", false, instance.mesh.index, 1});
    }

    std::size_t drawn = 0, lost = 0;
    for (const auto& [slot, textured] : meshes) {
        const Mesh& mesh = *state.meshes[slot].value->data;
        const auto report = [&, mesh_slot = slot](const char* code, std::uint64_t count, bool fatal = false) {
            issues.push_back({code, fatal, mesh_slot, count});
        };
        ++drawn;
        if (!all_finite(mesh.positions) || !all_finite(mesh.normals)) {
            report("nonfinite_vertices", 1, true);
            continue;
        }
        std::uint64_t empty = 0;
        for (std::size_t i = 0; i < mesh.indices.size(); i += 3) empty += degenerate(mesh, i);
        if (empty == mesh.indices.size() / 3) ++lost;
        if (empty > 0) report("degenerate_triangles", empty);
        if (textured && mesh.uvs.empty()) report("missing_uvs", 1);
        lint_topology(mesh, [&](const char* code, std::uint64_t count) { report(code, count); });
    }
    if (drawn > 0 && lost == drawn) issues.push_back({"nothing_but_degenerate_meshes", true, meshes.begin()->first, lost});
    return issues;
}

Bounds bounds_of(const SceneState& state, const std::vector<std::uint32_t>& instances) {
    Bounds box;
    for (std::uint32_t k : instances) {
        const Instance& i = *state.instances[k].value;
        for (std::uint32_t index : mesh_of(state, i).indices)
            grow(box, transform_point(i.transform.open, mesh_of(state, i).positions[index]));
    }
    return box;
}

std::vector<std::uint32_t> subject_instances(const SceneState& state, const Camera& camera) {
    const Vec3 eye = camera.position, forward = normalize(camera.target - camera.position);
    std::vector<std::uint32_t> solid, behind, sheets, all;
    for (std::uint32_t k = 0; k < state.instances.size(); ++k) {
        const auto& slot = state.instances[k].value;
        if (!slot || !is_drawn(*slot)) continue;
        all.push_back(k);
        if (emits(state, *slot)) continue;
        const Bounds b = bounds_of(state, {k});
        const bool surrounds = eye.x > b.lo.x && eye.x < b.hi.x && eye.y > b.lo.y && eye.y < b.hi.y &&
                               eye.z > b.lo.z && eye.z < b.hi.z;
        float nearest = 1e30f, farthest = -1e30f;  // along the view
        for (int c = 0; c < 8; ++c) {
            const float d = dot(Vec3{c & 1 ? b.hi.x : b.lo.x, c & 2 ? b.hi.y : b.lo.y, c & 4 ? b.hi.z : b.lo.z} - eye, forward);
            nearest = std::min(nearest, d), farthest = std::max(farthest, d);
        }
        const Vec3 size = b.hi - b.lo;
        const bool slab = std::min({size.x, size.y, size.z}) < 0.1f * std::max({size.x, size.y, size.z});
        if (flat(mesh_of(state, *slot))) sheets.push_back(k);
        else if (surrounds || (slab && nearest < 0.0f && farthest > 0.0f)) continue;
        else (farthest > 0.0f ? solid : behind).push_back(k);
    }
    return !solid.empty() ? solid : !behind.empty() ? behind : !sheets.empty() ? sheets : all;
}

Framing check_framing(const SceneState& state, std::uint32_t width, std::uint32_t height, const FrameRules& rules,
                      std::span<const std::uint32_t> chosen) {
    const Camera camera = camera_at(state.camera, state.camera.shutter_open);
    const CameraBasis basis = camera_basis(camera, width, height);
    const auto w = static_cast<float>(width), h = static_cast<float>(height);
    Framing f;
    std::array<float, 4> box{1e30f, 1e30f, -1e30f, -1e30f};
    bool front = false, back = false;
    const auto depth = [&](Vec3 p) { return dot(p - basis.position, basis.forward); };
    const auto add = [&](Vec3 p) {
        const FilmPoint at = camera_project(basis, p, w, h);
        const float x = at.x / w, y = 1.0f - at.y / h;
        box = {std::min(box[0], x), std::min(box[1], y), std::max(box[2], x), std::max(box[3], y)};
    };
    for (std::uint32_t k : subject_of(state, camera, chosen)) {
        const Instance& i = *state.instances[k].value;
        const Mesh& mesh = mesh_of(state, i);
        for (std::size_t t = 0; t < mesh.indices.size(); t += 3) {
            Vec3 p[3];
            for (int c = 0; c < 3; ++c) p[c] = transform_point(i.transform.open, mesh.positions[mesh.indices[t + c]]);
            for (int c = 0; c < 3; ++c) {
                const Vec3 a = p[c], b = p[(c + 1) % 3];
                const float da = depth(a), db = depth(b);
                if (da >= kNear) add(a), front = true;
                else back = true;
                if ((da >= kNear) != (db >= kNear)) add(a + (b - a) * ((kNear - da) / (db - da)));  // where it is cut off
            }
        }
    }
    f.behind = !front;
    f.near_clipped = front && back;
    if (!front) return f;
    // What is cut off at the camera reaches very far out.
    for (float& v : box) v = std::clamp(v, -10.0f, 10.0f);
    f.bbox = box;
    f.fill = std::max(0.0f, std::min(box[2], 1.0f) - std::max(box[0], 0.0f)) *
             std::max(0.0f, std::min(box[3], 1.0f) - std::max(box[1], 0.0f));
    constexpr float kSlack = 1e-4f;
    f.left = box[0] < rules.safe[0] - kSlack;
    f.bottom = box[1] < rules.safe[1] - kSlack;
    f.right = box[2] > rules.safe[2] + kSlack;
    f.top = box[3] > rules.safe[3] + kSlack;
    f.ok = !f.near_clipped && !f.left && !f.bottom && !f.right && !f.top && f.fill >= rules.min_fill;
    return f;
}

std::array<View, 6> review_views(const SceneState& state, float aspect, std::span<const std::uint32_t> chosen) {
    const std::vector<std::uint32_t> subject = subject_of(state, state.camera, chosen);
    Bounds box = bounds_of(state, subject);
    if (box.empty()) box = {{-1, -1, -1}, {1, 1, 1}};
    const Vec3 centre = (box.lo + box.hi) * 0.5f;
    constexpr float kFov = 35.0f;
    const float tall = std::tan(0.5f * kFov * kPi / 180.0f), wide = tall * aspect;

    // `away` is from the subject to the camera.
    const auto view = [&](const char* label, Vec3 away, Vec3 up) {
        const Vec3 forward = -normalize(away), right = normalize(cross(forward, up)), above = cross(right, forward);
        const float radius = std::max(0.5f * length(box.hi - box.lo), 1e-3f);
        float distance = radius * 0.1f;
        for (int k = 0; k < 8; ++k) {
            const Vec3 q = Vec3{k & 1 ? box.hi.x : box.lo.x, k & 2 ? box.hi.y : box.lo.y, k & 4 ? box.hi.z : box.lo.z} - centre;
            distance = std::max({distance, std::abs(dot(q, right)) / (0.9f * wide) - dot(q, forward),
                                 std::abs(dot(q, above)) / (0.9f * tall) - dot(q, forward), radius * 0.1f - dot(q, forward)});
        }
        View v{label, {}, {}};
        v.camera.position = centre - forward * distance;
        v.camera.target = centre;
        v.camera.up = up;
        v.camera.vfov_deg = kFov;
        for (std::uint32_t k = 0; k < state.instances.size(); ++k) {
            const auto& slot = state.instances[k].value;
            if (!slot || !is_drawn(*slot) || emits(state, *slot) || std::count(subject.begin(), subject.end(), k)) continue;
            const Mesh& mesh = mesh_of(state, *slot);
            const std::size_t face = largest_face(mesh);
            if (!flat(mesh) || face == mesh.indices.size()) continue;
            Vec3 p[3];
            for (int c = 0; c < 3; ++c) p[c] = transform_point(slot->transform.open, mesh.positions[mesh.indices[face + c]]);
            const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
            if (dot(n, v.camera.position - p[0]) * dot(n, centre - p[0]) < 0.0f) v.hidden.push_back(k);
        }
        return v;
    };
    const float c45 = std::cos(kPi / 4), s35 = std::sin(35.0f * kPi / 180.0f), c35 = std::cos(35.0f * kPi / 180.0f);
    Camera own = camera_at(state.camera, state.camera.shutter_open);
    own.end.reset();
    own.shutter_open = own.shutter_close = 0.0f;
    return {view("FRONT", {0, 0, 1}, {0, 1, 0}), view("LEFT", {-1, 0, 0}, {0, 1, 0}),
            view("BACK", {0, 0, -1}, {0, 1, 0}), view("TOP", {0, 1, 0}, {0, 0, -1}),
            view("ISO 45", {c35 * c45, s35, c35 * c45}, {0, 1, 0}), View{"CAMERA", own, {}}};
}

}  // namespace sora::scene
