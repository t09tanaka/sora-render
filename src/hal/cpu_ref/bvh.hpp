// Small binary BVH used for both levels of the CPU backend.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "sora/shared/vec.h"

namespace sora::hal {

struct Aabb {
    std::array<float, 3> lo{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
    std::array<float, 3> hi{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()};

    void add(Vec3 p) {
        const std::array<float, 3> v{p.x, p.y, p.z};
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], v[a]);
            hi[a] = std::max(hi[a], v[a]);
        }
    }
    void add(const Aabb& b) {
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], b.lo[a]);
            hi[a] = std::max(hi[a], b.hi[a]);
        }
    }
};

class Bvh {
public:
    void build(const std::vector<Aabb>& boxes) {
        nodes_.clear();
        order_.resize(boxes.size());
        std::iota(order_.begin(), order_.end(), 0u);
        if (!boxes.empty()) split(boxes, 0, static_cast<std::uint32_t>(boxes.size()));
    }

    // Calls leaf(item, t_max) for candidate items; the callback shortens t_max on a hit and
    // returns true to stop the traversal.
    template <class Leaf>
    void traverse(Vec3 origin, Vec3 direction, float t_max, const Leaf& leaf) const {
        if (nodes_.empty()) return;
        const std::array<float, 3> o{origin.x, origin.y, origin.z};
        const std::array<float, 3> inv{1.0f / direction.x, 1.0f / direction.y, 1.0f / direction.z};
        std::array<std::uint32_t, 64> stack;
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const Node& n = nodes_[stack[--top]];
            if (!hit(n.box, o, inv, t_max)) continue;
            if (n.count == 0) {
                const bool flip = inv[n.axis] < 0.0f;
                const std::uint32_t left = static_cast<std::uint32_t>(&n - nodes_.data()) + 1;
                stack[top++] = flip ? left : n.first;
                stack[top++] = flip ? n.first : left;
                continue;
            }
            for (std::uint32_t i = 0; i < n.count; ++i)
                if (leaf(order_[n.first + i], t_max)) return;
        }
    }

private:
    struct Node {
        Aabb box;
        std::uint32_t first = 0;  // leaf: first item; inner: right child (the left one follows)
        std::uint32_t count = 0;  // zero for inner nodes
        int axis = 0;
    };

    static bool hit(const Aabb& b, const std::array<float, 3>& o, const std::array<float, 3>& inv, float t_max) {
        float t0 = 0.0f, t1 = t_max;
        for (int a = 0; a < 3; ++a) {
            float n = (b.lo[a] - o[a]) * inv[a];
            float f = (b.hi[a] - o[a]) * inv[a];
            if (n > f) std::swap(n, f);
            // Written so that NaN (0 * inf) leaves the interval untouched; 1 + 3 ulp slack.
            if (n > t0) t0 = n;
            if (f * 1.0000004f < t1) t1 = f * 1.0000004f;
        }
        return t0 <= t1;
    }

    // Median split over the widest centroid axis: depth stays below log2(n) + 1.
    std::uint32_t split(const std::vector<Aabb>& boxes, std::uint32_t begin, std::uint32_t end) {
        const auto index = static_cast<std::uint32_t>(nodes_.size());
        nodes_.emplace_back();
        Aabb box, centroids;
        for (std::uint32_t i = begin; i < end; ++i) {
            const Aabb& b = boxes[order_[i]];
            box.add(b);
            centroids.add(vec3(b.lo[0] + b.hi[0], b.lo[1] + b.hi[1], b.lo[2] + b.hi[2]));
        }
        int axis = 0;
        for (int a = 1; a < 3; ++a)
            if (centroids.hi[a] - centroids.lo[a] > centroids.hi[axis] - centroids.lo[axis]) axis = a;
        if (end - begin <= 2) {
            nodes_[index] = {box, begin, end - begin, axis};
            return index;
        }
        const std::uint32_t middle = begin + (end - begin) / 2;
        std::nth_element(order_.begin() + begin, order_.begin() + middle, order_.begin() + end,
                         [&](std::uint32_t a, std::uint32_t b) {
                             return boxes[a].lo[axis] + boxes[a].hi[axis] < boxes[b].lo[axis] + boxes[b].hi[axis];
                         });
        split(boxes, begin, middle);
        const std::uint32_t right = split(boxes, middle, end);
        nodes_[index] = {box, right, 0, axis};
        return index;
    }

    std::vector<Node> nodes_;
    std::vector<std::uint32_t> order_;
};

}  // namespace sora::hal
