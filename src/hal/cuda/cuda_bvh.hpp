// Host construction and stackless traversal shared by device code and the CPU-only tests.
#pragma once

#include "core/light_tree.hpp"
#include "core/scene.hpp"
#include "hal/cpu_ref/bvh.hpp"

namespace sora::hal::gpu {

// Preorder. On a miss, skip both children. One primitive per leaf keeps the
// original draw-list and triangle indices intact (also used to index lights).
struct Node {
    float lo[3], hi[3];
    u32 skip, item;
};
static_assert(sizeof(Node) == 32);

class Builder {
public:
    explicit Builder(const std::vector<Aabb>& boxes) : boxes_(boxes), order_(boxes.size()) {
        std::iota(order_.begin(), order_.end(), 0u);
    }

    std::vector<Node> build() {
        if (order_.empty()) return {};
        if (order_.size() > UINT32_MAX / 2) throw std::length_error("CUDA BVH too large");
        nodes_.reserve(2 * order_.size() - 1);
        split(0, static_cast<u32>(order_.size()), 0);
        return std::move(nodes_);
    }

private:
    const std::vector<Aabb>& boxes_;
    std::vector<u32> order_;
    std::vector<Node> nodes_;

    static float area(const Aabb& b) {
        const float x = b.hi[0] - b.lo[0], y = b.hi[1] - b.lo[1], z = b.hi[2] - b.lo[2];
        return x * y + x * z + y * z;
    }

    // Binned surface area heuristic. Fall back to balanced splits for
    // coincident centroids and pathological distributions.
    void split(u32 begin, u32 end, u32 depth) {
        const u32 root = static_cast<u32>(nodes_.size());
        Aabb box, centers;
        auto center = [&](u32 i, int a) { return (boxes_[i].lo[a] + boxes_[i].hi[a]) * 0.5f; };
        for (u32 i = begin; i < end; ++i) {
            const u32 id = order_[i];
            box.add(boxes_[id]);
            centers.add(vec3(center(id, 0), center(id, 1), center(id, 2)));
        }
        Node n{};
        std::copy_n(box.lo.begin(), 3, n.lo);
        std::copy_n(box.hi.begin(), 3, n.hi);
        n.skip = root + 1;
        n.item = end - begin == 1 ? order_[begin] : kNoHit;
        nodes_.push_back(n);
        if (n.item != kNoHit) return;

        constexpr int bins = 12;
        auto bin = [&](u32 id, int a) {
            float u = (center(id, a) - centers.lo[a]) / (centers.hi[a] - centers.lo[a]);
            return std::clamp(int(u * bins), 0, bins - 1);
        };
        int axis = -1, cut = 0;
        float best = std::numeric_limits<float>::infinity();
        for (int a = 0; a < 3 && depth < 48 && end - begin > 2; ++a) {
            if (centers.hi[a] <= centers.lo[a]) continue;
            Aabb bounds[bins], right[bins];
            u32 count[bins]{};
            for (u32 i = begin; i < end; ++i) {
                const int b = bin(order_[i], a);
                bounds[b].add(boxes_[order_[i]]);
                ++count[b];
            }
            Aabb left, suffix;
            for (int b = bins - 1; b > 0; --b) {
                suffix.add(bounds[b]);
                right[b] = suffix;
            }
            u32 size = 0;
            for (int b = 1; b < bins; ++b) {
                left.add(bounds[b - 1]);
                size += count[b - 1];
                if (!size || size == end - begin) continue;
                const float cost = size * area(left) + (end - begin - size) * area(right[b]);
                if (cost < best) {
                    best = cost;
                    axis = a;
                    cut = b;
                }
            }
        }
        u32 mid = begin + (end - begin) / 2;
        if (axis >= 0)
            mid = static_cast<u32>(std::partition(order_.begin() + begin, order_.begin() + end,
                                                  [&](u32 i) { return bin(i, axis) < cut; }) - order_.begin());
        split(begin, mid, depth + 1);
        split(mid, end, depth + 1);
        nodes_[root].skip = static_cast<u32>(nodes_.size());
    }
};

inline std::vector<Node> build_blas(const scene::Mesh& mesh) {
    std::vector<Aabb> boxes(mesh.indices.size() / 3);
    for (std::size_t i = 0; i < mesh.indices.size(); ++i) boxes[i / 3].add(mesh.positions[mesh.indices[i]]);
    return Builder(boxes).build();
}

inline std::vector<Node> build_tlas(const scene::SceneState& state, const scene::DrawList& list) {
    std::vector<Aabb> boxes(list.instances.size());
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto& in = list.instances[i];
        for (Vec3 p : state.meshes[in.mesh].value->data->positions) {
            boxes[i].add(transform_point(in.transform.open, p));
            boxes[i].add(transform_point(in.transform.close, p));
        }
    }
    return Builder(boxes).build();
}

struct MeshView {
    const Node* nodes;
    const Vec3 *positions, *normals;
    const u32* indices;
};
struct World {
    const Node* nodes;
    const MeshView* meshes;
    const scene::DrawInstance* instances;
    const Material* materials;
    const LightItem* lights;
    const LightNode* light_tree = nullptr;  // null unless lamps are chosen with it
    const u32* light_trails = nullptr;      // by light, see light_tree_pdf()
};

SORA_HD bool overlaps(const Node& n, Vec3 origin, Vec3 direction, float limit) {
    const float o[] = {origin.x, origin.y, origin.z}, d[] = {direction.x, direction.y, direction.z};
    float near_t = 0;
    for (int a = 0; a < 3; ++a) {
        // The reciprocal of a subnormal number may be infinite, and NaN for a ray that starts on the side of the box.
        // Within any distance that counts such a ray stays where it is on this axis.
        if (f_abs(d[a]) < 1.17549435e-38f) {
            if (o[a] < n.lo[a] || o[a] > n.hi[a]) return false;
            continue;
        }
        const float inv = 1 / d[a];
        const float x = (n.lo[a] - o[a]) * inv, y = (n.hi[a] - o[a]) * inv;
        near_t = f_max(near_t, f_min(x, y));
        limit = f_min(limit, f_max(x, y) * 1.0000004f);
    }
    return near_t <= limit;
}

// Returns a leaf and advances the cursor past it.
SORA_HD u32 next_leaf(const Node* nodes, u32& i, Vec3 o, Vec3 d, float limit) {
    while (nodes && i < nodes[0].skip) {
        const Node& n = nodes[i++];
        if (!overlaps(n, o, d, limit)) i = n.skip;
        else if (n.item != kNoHit) return n.item;
    }
    return kNoHit;
}

SORA_HD HitItem closest(World w, Vec3 origin, Vec3 direction, float limit, float time, bool any = false) {
    HitItem hit{limit, kNoHit, 0, 0, 0};
    u32 top = 0;
    for (;;) {
        const u32 i = next_leaf(w.nodes, top, origin, direction, hit.distance);
        if (i == kNoHit) return hit;
        const auto& in = w.instances[i];
        const auto m = lerp(in.transform.open, in.transform.close, time);
        const Vec3 x = cross(m.c1, m.c2), y = cross(m.c2, m.c0), z = cross(m.c0, m.c1);
        const float det = dot(m.c0, x);
        if (det == 0) continue;
        const Vec3 v = origin - m.t;
        const Vec3 o = vec3(dot(x, v), dot(y, v), dot(z, v)) / det;
        // Do not normalize: the local ray still measures world-space distances.
        const Vec3 d = vec3(dot(x, direction), dot(y, direction), dot(z, direction)) / det;
        const MeshView mesh = w.meshes[in.mesh];
        u32 local = 0;
        for (;;) {
            const u32 p = next_leaf(mesh.nodes, local, o, d, hit.distance);
            if (p == kNoHit) break;
            const u32* idx = mesh.indices + 3 * p;
            const Vec3 a = mesh.positions[idx[0]], e = mesh.positions[idx[1]] - a, f = mesh.positions[idx[2]] - a;
            const Vec3 h = cross(d, f), s = o - a, q = cross(s, e);
            const float denom = dot(e, h);
            if (denom == 0) continue;
            const float inv = 1 / denom;
            const float b1 = dot(s, h) * inv, b2 = dot(d, q) * inv, t = dot(f, q) * inv;
            if (b1 >= 0 && b2 >= 0 && b1 + b2 <= 1 && t > 0 && t < hit.distance) {
                hit = {t, i, p, b1, b2};
                if (any) return hit;
            }
        }
    }
}

}  // namespace sora::hal::gpu
