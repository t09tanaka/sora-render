#include "hal/refit_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>

namespace sora::hal {

namespace {

using Box = RefitProxy::Box;
using Node = RefitProxy::Node;

constexpr std::size_t kClusters = 32, kLeavesPerCluster = 4, kSampledTriangles = 4096;
constexpr std::uint32_t kNeighbours = 32;  // how far to look for the neighbours of a triangle, in the order of the mesh

constexpr Box kEmpty{{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};

void add(Box& box, Vec3 p) {
    box.low = {std::min(box.low.x, p.x), std::min(box.low.y, p.y), std::min(box.low.z, p.z)};
    box.high = {std::max(box.high.x, p.x), std::max(box.high.y, p.y), std::max(box.high.z, p.z)};
}
Box join(Box a, const Box& b) {
    add(a, b.low);
    add(a, b.high);
    return a;
}
// Half of the surface.
double area(const Box& b) {
    const double x = static_cast<double>(b.high.x) - static_cast<double>(b.low.x),
                 y = static_cast<double>(b.high.y) - static_cast<double>(b.low.y),
                 z = static_cast<double>(b.high.z) - static_cast<double>(b.low.z);
    return x * y + y * z + z * x;
}
double ratio(double now, double before) {
    if (before > 0.0) return now / before;
    return now > 0.0 ? std::numeric_limits<double>::infinity() : 1.0;
}
float along(Vec3 v, int axis) { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; }
int longest_axis(const Box& b) {
    const Vec3 size = b.high - b.low;
    return size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
}

// Splits where the boxes of both sides are smallest for what they hold. Returns the number of the node.
std::int32_t build_tree(const std::vector<Box>& boxes, std::span<std::uint32_t> items, std::vector<Node>& tree) {
    if (items.size() == 1) {
        tree.push_back({items[0], -1, -1});
        return static_cast<std::int32_t>(tree.size()) - 1;
    }
    const auto sort = [&](int axis) {
        std::stable_sort(items.begin(), items.end(), [&](std::uint32_t a, std::uint32_t b) {
            return along(boxes[a].low + boxes[a].high, axis) < along(boxes[b].low + boxes[b].high, axis);
        });
    };
    double best = std::numeric_limits<double>::infinity();
    int best_axis = 0;
    std::size_t best_split = items.size() / 2;
    std::vector<double> left(items.size());
    for (int axis = 0; axis < 3; ++axis) {
        sort(axis);
        Box sweep = kEmpty;
        for (std::size_t i = 0; i < items.size(); ++i) {
            sweep = join(sweep, boxes[items[i]]);
            left[i] = area(sweep);
        }
        sweep = kEmpty;
        for (std::size_t i = items.size() - 1; i > 0; --i) {
            sweep = join(sweep, boxes[items[i]]);
            const double cost = left[i - 1] * static_cast<double>(i) + area(sweep) * static_cast<double>(items.size() - i);
            if (cost < best) best = cost, best_axis = axis, best_split = i;
        }
    }
    sort(best_axis);
    const std::int32_t a = build_tree(boxes, items.first(best_split), tree);
    const std::int32_t b = build_tree(boxes, items.subspan(best_split), tree);
    tree.push_back({0, a, b});
    return static_cast<std::int32_t>(tree.size()) - 1;
}

std::vector<Node> build_tree(const std::vector<Box>& boxes) {
    std::vector<std::uint32_t> items(boxes.size());
    std::iota(items.begin(), items.end(), 0u);
    std::vector<Node> tree;
    if (!items.empty()) build_tree(boxes, items, tree);
    return tree;
}

// The sum of all boxes of the tree, which rays meet in proportion to their surface.
double tree_cost(const std::vector<Node>& tree, const std::vector<Box>& boxes) {
    std::vector<Box> all(tree.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < tree.size(); ++i) {  // children come first
        const Node& n = tree[i];
        all[i] = n.left < 0 ? boxes[n.box] : join(all[static_cast<std::size_t>(n.left)], all[static_cast<std::size_t>(n.right)]);
        sum += area(all[i]);
    }
    return sum;
}

}  // namespace

RefitProxy::RefitProxy(const scene::Mesh& mesh) {
    const std::size_t triangles = mesh.indices.size() / 3;
    const auto corner = [&](std::size_t t, std::size_t k) { return mesh.indices[t * 3 + k]; };
    const auto center = [&](std::size_t t) {
        return mesh.positions[corner(t, 0)] + mesh.positions[corner(t, 1)] + mesh.positions[corner(t, 2)];
    };
    std::vector<std::size_t> sample(std::min(triangles, kSampledTriangles));
    for (std::size_t i = 0; i < sample.size(); ++i) sample[i] = i * triangles / sample.size();

    // Halves the sample along its longest axis, over and over.
    std::vector<std::span<std::size_t>> parts;
    if (!sample.empty()) parts.push_back(sample);
    while (!parts.empty() && parts.size() < kClusters && parts.front().size() >= 8) {
        std::vector<std::span<std::size_t>> halves;
        for (const auto part : parts) {
            Box box = kEmpty;
            for (const std::size_t t : part) add(box, center(t));
            const int axis = longest_axis(box);
            const std::size_t half = part.size() / 2;
            std::nth_element(part.begin(), part.begin() + static_cast<std::ptrdiff_t>(half), part.end(),
                             [&](std::size_t a, std::size_t b) {
                                 const float x = along(center(a), axis), y = along(center(b), axis);
                                 return x < y || (x == y && a < b);
                             });
            halves.push_back(part.first(half));
            halves.push_back(part.subspan(half));
        }
        parts = std::move(halves);
    }

    static constexpr Vec3 kDirections[] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}, {1, -1, 1}, {1, 1, -1}};
    for (const auto part : parts) {
        Cluster& cluster = clusters_.emplace_back();
        cluster.fill(corner(part[0], 0));
        for (const std::size_t t : part)
            for (std::size_t k = 0; k < 3; ++k)
                for (std::size_t d = 0; d < std::size(kDirections); ++d) {
                    const std::uint32_t v = corner(t, k);
                    const float reach = dot(mesh.positions[v], kDirections[d]);
                    if (reach < dot(mesh.positions[cluster[2 * d]], kDirections[d])) cluster[2 * d] = v;
                    if (reach > dot(mesh.positions[cluster[2 * d + 1]], kDirections[d])) cluster[2 * d + 1] = v;
                }
        // Four triangles that lie together, as in a leaf of the structure.
        for (std::size_t i = 0; i < std::min(kLeavesPerCluster, part.size()); ++i) {
            const std::size_t seed = part[i * part.size() / std::min(kLeavesPerCluster, part.size())];
            std::vector<std::pair<float, std::size_t>> near;
            const std::size_t first = seed - std::min<std::size_t>(seed, kNeighbours);
            for (std::size_t t = first; t < std::min(triangles, seed + kNeighbours); ++t) {
                const Vec3 away = center(t) - center(seed);
                near.push_back({t == seed ? -1.0f : dot(away, away), t});
            }
            const std::size_t count = std::min<std::size_t>(near.size(), 4);
            std::partial_sort(near.begin(), near.begin() + static_cast<std::ptrdiff_t>(count), near.end());
            Leaf& leaf = leaves_.emplace_back();
            for (std::size_t k = 0; k < leaf.size(); ++k) leaf[k] = corner(near[k / 3 % count].second, k % 3);
        }
    }
    tree_ = build_tree(cluster_boxes(mesh.positions));
    leaf_bloat_ = leaf_bloat(mesh.positions);
}

std::vector<Box> RefitProxy::cluster_boxes(const std::vector<Vec3>& positions) const {
    std::vector<Box> boxes(clusters_.size(), kEmpty);
    for (std::size_t i = 0; i < boxes.size(); ++i)
        for (const std::uint32_t v : clusters_[i]) add(boxes[i], positions[v]);
    return boxes;
}

// The surface of the leaves, relative to that of the triangles in them. Relative to the box around everything it would
// shrink while a long thing turns, although rays then take longer.
double RefitProxy::leaf_bloat(const std::vector<Vec3>& positions) const {
    double sum = 0.0, triangles = 0.0;
    for (const Leaf& leaf : leaves_) {
        Box box = kEmpty;
        for (const std::uint32_t v : leaf) add(box, positions[v]);
        sum += area(box);
        for (std::size_t k = 0; k < leaf.size(); k += 3) {
            const Vec3 corner = positions[leaf[k]];
            triangles += static_cast<double>(length(cross(positions[leaf[k + 1]] - corner, positions[leaf[k + 2]] - corner)));
        }
    }
    // None at all for a mesh without surface. No structure made for that is of any use to what grows out of it.
    return triangles > 0.0 ? sum / triangles : 0.0;
}

double RefitProxy::slowdown(const std::vector<Vec3>& positions) const {
    if (clusters_.empty()) return 1.0;
    const std::vector<Box> boxes = cluster_boxes(positions);
    const double upper = ratio(tree_cost(tree_, boxes), tree_cost(build_tree(boxes), boxes));
    const double lower = ratio(leaf_bloat(positions), leaf_bloat_);
    // Measured with a cylinder of 100,000 triangles in a small scene, at 45 degrees: 8% when it bends and 13% when it
    // turns, where this says 9% and 14%.
    return 0.35 * std::max(1.0, upper) + 0.65 * std::max(1.0, lower);
}

double refit_excess_ms(double slowdown, std::uint64_t rays) {
    // Of a frame of path tracing on an M2 Max. What matters is the relation to the costs below, which other GPUs change
    // far less than either of them.
    constexpr double kMsPerRay = 1.4e-6;
    return rays == 0 ? 0.0 : (slowdown - 1.0) * static_cast<double>(rays) * kMsPerRay;
}

bool rebuild_is_due(double excess_ms, std::uint64_t triangles) {
    // Measured there: a build with 100,000 triangles takes 2.0 ms more than a refit, one with 500,000 6.0 ms.
    const double rebuild_ms = 0.975 + 1.0e-5 * static_cast<double>(triangles);
    // sqrt(1 - e^2) is the best threshold if slowdown() is wrong by up to the share e = 0.25.
    constexpr double kThreshold = 0.968;
    return excess_ms >= kThreshold * rebuild_ms;
}

}  // namespace sora::hal
