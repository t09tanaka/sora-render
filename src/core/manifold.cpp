#include "core/manifold.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace sora::scene {

namespace {

constexpr std::uint32_t kLeafSize = 1;

const Mesh& mesh_of(const SceneState& state, const DrawInstance& in) { return *state.meshes[in.mesh].value->data; }

float width_of(const SceneState& state, const DrawInstance& in) {
    if (!(in.transform.open == in.transform.close)) return 0.0f;
    return mirror_width(*state.materials[in.material].value);
}

struct Bounds {
    std::array<float, 6> low, high;  // of points and of normals
    float width = 0.0f;
    Bounds() {
        low.fill(std::numeric_limits<float>::infinity());
        high.fill(-std::numeric_limits<float>::infinity());
    }
    void add(Vec3 p, Vec3 n) {
        const std::array<float, 6> v{p.x, p.y, p.z, n.x, n.y, n.z};
        for (std::size_t k = 0; k < 6; ++k) {
            low[k] = std::min(low[k], v[k]);
            high[k] = std::max(high[k], v[k]);
        }
    }
    void add(const MirrorTriangle& t) {
        const CurvedTriangle& c = t.shape;
        add(c.v0, c.n0);
        add(c.v0 + c.e1, c.n0 + c.n1);
        add(c.v0 + c.e2, c.n0 + c.n2);
        width = std::max(width, t.width);
    }
};

class Builder {
public:
    Builder(std::vector<MirrorTriangle>& triangles, std::vector<MirrorNode>& nodes) : triangles_(triangles), nodes_(nodes) {
        const Bounds all = bounds(0, static_cast<std::uint32_t>(triangles.size()));
        for (std::size_t k = 0; k < 3; ++k) size_ = std::max(size_, all.high[k] - all.low[k]);
        build(0, static_cast<std::uint32_t>(triangles.size()));
    }

private:
    Bounds bounds(std::uint32_t begin, std::uint32_t end) const {
        Bounds b;
        for (std::uint32_t i = begin; i < end; ++i) b.add(triangles_[i]);
        return b;
    }

    // Halves the triangles where they differ most, be it in their place or in their normal.
    void build(std::uint32_t begin, std::uint32_t end) {
        const Bounds b = bounds(begin, end);
        const std::size_t index = nodes_.size();
        MirrorNode node{};
        node.low = {b.low[0], b.low[1], b.low[2]};
        node.high = {b.high[0], b.high[1], b.high[2]};
        node.normal_low = {b.low[3], b.low[4], b.low[5]};
        node.normal_high = {b.high[3], b.high[4], b.high[5]};
        node.width = b.width;
        nodes_.push_back(node);
        if (end - begin <= kLeafSize) {
            nodes_[index].first = begin;
            nodes_[index].count = end - begin;
        } else {
            std::size_t axis = 0;
            float widest = -1.0f;
            for (std::size_t k = 0; k < 6; ++k) {
                const float extent = (b.high[k] - b.low[k]) / (k < 3 ? std::max(size_, 1e-30f) : 2.0f);
                if (extent > widest) {
                    widest = extent;
                    axis = k;
                }
            }
            const auto key = [axis](const MirrorTriangle& t) {
                const CurvedTriangle& c = t.shape;
                const Vec3 v = axis < 3 ? c.v0 * 3.0f + c.e1 + c.e2 : c.n0 * 3.0f + c.n1 + c.n2;
                return axis % 3 == 0 ? v.x : axis % 3 == 1 ? v.y : v.z;
            };
            const std::uint32_t middle = begin + (end - begin) / 2;
            std::nth_element(triangles_.begin() + begin, triangles_.begin() + middle, triangles_.begin() + end,
                             [&](const MirrorTriangle& x, const MirrorTriangle& y) { return key(x) < key(y); });
            build(begin, middle);
            build(middle, end);
        }
        nodes_[index].skip = static_cast<std::uint32_t>(nodes_.size());
    }

    std::vector<MirrorTriangle>& triangles_;
    std::vector<MirrorNode>& nodes_;
    float size_ = 0.0f;
};

std::uint64_t nodes_for(std::uint64_t triangles) {
    return triangles <= kLeafSize ? 1 : 1 + nodes_for(triangles / 2) + nodes_for(triangles - triangles / 2);
}

// What is small enough to be looked for in mirrors, and its share of the light samples.
struct SmallLights {
    std::vector<MirrorInstance> instances;
    float lamps = 0.0f, sun = 0.0f;
};
SmallLights small_lights(const SceneState& state, const DrawList& list, const SkyLights& sky) {
    SmallLights m;
    // The largest distance that a lamp can be away from a mirror.
    Vec3 low = vec3(INFINITY), high = vec3(-INFINITY);
    const auto each_point = [&](const DrawInstance& in, const auto& visit) {
        for (Vec3 p : mesh_of(state, in).positions)
            for (const Affine& at : {in.transform.open, in.transform.close}) visit(transform_point(at, p));
    };
    for (const DrawInstance& in : list.instances) {
        MirrorInstance& out = m.instances.emplace_back(width_of(state, in), 0.0f);
        Vec3 from = vec3(INFINITY), to = vec3(-INFINITY);
        each_point(in, [&](Vec3 p) {
            from = {std::min(from.x, p.x), std::min(from.y, p.y), std::min(from.z, p.z)};
            to = {std::max(to.x, p.x), std::max(to.y, p.y), std::max(to.z, p.z)};
        });
        low = {std::min(low.x, from.x), std::min(low.y, from.y), std::min(low.z, from.z)};
        high = {std::max(high.x, to.x), std::max(high.y, to.y), std::max(high.z, to.z)};
        if (in.first_light == kNoLight) continue;
        const Vec3 center = (from + to) * 0.5f;
        each_point(in, [&](Vec3 p) { out.lamp_radius2 = std::max(out.lamp_radius2, dot(p - center, p - center)); });
    }
    const float diameter = length(high - low);
    if (std::any_of(m.instances.begin(), m.instances.end(), [&](const MirrorInstance& in) { return small_lamp(in, diameter); }))
        m.lamps = sky.lamp_share;
    if (!is_black(sky.sun_radiance) && sky.sun_chord2 > 0.0f && sky.sun_chord2 <= kLargestSunChord2) m.sun = sky.sun_share;
    return m;
}

}  // namespace

MirrorCounts count_mirrors(const SceneState& state, const DrawList& list, const SkyLights& sky) {
    MirrorCounts counts;
    for (const DrawInstance& in : list.instances)
        if (width_of(state, in) != 0.0f) counts.triangles += mesh_of(state, in).indices.size() / 3;
    if (counts.triangles == 0) return counts;
    const SmallLights lights = small_lights(state, list, sky);
    if (!(lights.lamps + lights.sun > 0.0f)) return {};
    counts.nodes = nodes_for(counts.triangles);
    return counts;
}

MirrorScene build_mirrors(const SceneState& state, const DrawList& list, const SkyLights& sky) {
    MirrorScene m;
    SmallLights lights = small_lights(state, list, sky);
    m.instances = std::move(lights.instances);
    const float share = lights.lamps + lights.sun;
    if (!(share > 0.0f)) return m;

    for (std::uint32_t i = 0; i < list.instances.size(); ++i) {
        if (m.instances[i].width == 0.0f) continue;
        const DrawInstance& in = list.instances[i];
        const Mesh& mesh = mesh_of(state, in);
        const Affine& at = in.transform.open;
        for (std::uint32_t p = 0; p * 3 < mesh.indices.size(); ++p) {
            std::array<Vec3, 3> v, n;
            float longest = 0.0f;
            for (std::uint32_t k = 0; k < 3; ++k) {
                v[k] = transform_point(at, mesh.positions[mesh.indices[p * 3 + k]]);
                if (!mesh.normals.empty()) n[k] = transform_normal(at, mesh.normals[mesh.indices[p * 3 + k]]);
            }
            if (mesh.normals.empty()) n.fill(cross(v[1] - v[0], v[2] - v[0]));
            for (Vec3 normal : n) longest = std::max(longest, length(normal));
            if (!(longest > 0.0f)) continue;
            const float scale = 1.0f / longest;
            const MirrorTriangle t{{v[0], v[1] - v[0], v[2] - v[0], n[0] * scale, (n[1] - n[0]) * scale, (n[2] - n[0]) * scale},
                                   m.instances[i].width, i, p};
            if (usable_mirror(t.shape)) m.triangles.push_back(t);
        }
    }
    if (m.triangles.empty()) return m;
    Builder(m.triangles, m.nodes);
    m.lights = {lights.lamps / share, lights.sun / share, kMirrorChance / share, static_cast<std::uint32_t>(m.nodes.size())};
    return m;
}

}  // namespace sora::scene
