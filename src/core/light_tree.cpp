#include "core/light_tree.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>

namespace sora::scene {

namespace {

constexpr double kFullTurn = 3.14159265358979323846;  // as half an angle: a cone that holds all directions

struct D3 {
    double x, y, z;
};
D3 wide(Vec3 v) { return {v.x, v.y, v.z}; }
Vec3 narrow(D3 v) { return vec3(static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)); }
D3 operator+(D3 a, D3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D3 operator*(D3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 cross(D3 a, D3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double length(D3 a) { return std::sqrt(dot(a, a)); }

struct Cone {
    D3 axis{0, 0, 1};
    double angle = -1.0;  // below zero for no direction at all
};

Cone merge(const Cone& a, const Cone& b) {
    if (a.angle < b.angle) return merge(b, a);
    if (b.angle < 0.0 || a.angle >= kFullTurn) return a;
    const double cosine = dot(a.axis, b.axis);
    // Most lamps of a mesh face much the same way, and this is what a build spends its time on.
    if (a.axis.x == b.axis.x && a.axis.y == b.axis.y && a.axis.z == b.axis.z) return a;
    const D3 turn = cross(a.axis, b.axis);
    const double sine = length(turn), between = std::atan2(sine, cosine);
    if (between + b.angle <= a.angle) return a;
    const double angle = 0.5 * (a.angle + b.angle + between);
    if (angle >= kFullTurn || sine < 1e-9) {
        if (cosine > 0.0) return {a.axis, std::min(a.angle + between, kFullTurn)};
        return {a.axis, kFullTurn};
    }
    const double by = angle - a.angle;
    const D3 side = cross(turn * (1.0 / sine), a.axis);
    const D3 axis = a.axis * std::cos(by) + side * std::sin(by);
    return {axis * (1.0 / length(axis)), angle};
}

struct Cluster {
    D3 low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300};
    Cone normals;
    double edge_cos = 1.0;
    double power = 0.0;
    std::uint32_t count = 0;

    void add(const Cluster& b) {
        low = {std::min(low.x, b.low.x), std::min(low.y, b.low.y), std::min(low.z, b.low.z)};
        high = {std::max(high.x, b.high.x), std::max(high.y, b.high.y), std::max(high.z, b.high.z)};
        normals = merge(normals, b.normals);
        edge_cos = std::min(edge_cos, b.edge_cos);
        power += b.power;
        count += b.count;
    }
    // The surface area orientation heuristic of the paper, without its factor for long boxes.
    double cost() const {
        if (count == 0) return 0.0;
        const D3 d = high + low * -1.0;
        const double area = 2.0 * (d.x * d.y + d.y * d.z + d.z * d.x), o = std::max(normals.angle, 0.0),
                     edge = std::acos(edge_cos), w = std::min(o + edge, kFullTurn);
        const double solid = 2.0 * kFullTurn * (1.0 - std::cos(o)) +
                             0.5 * kFullTurn * (2.0 * w * std::sin(o) - std::cos(o - 2.0 * w) - 2.0 * o * std::sin(o) + std::cos(o));
        return power * area * solid;
    }
};

double along(D3 v, int axis) { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; }

class Builder {
public:
    explicit Builder(const std::vector<LightBounds>& lights) {
        for (const LightBounds& l : lights) {
            Cluster c;
            c.low = wide(l.low);
            c.high = wide(l.high);
            c.normals = {wide(l.axis), l.normal_angle};
            c.edge_cos = l.edge_cos;
            c.power = l.power;
            c.count = 1;
            order_.push_back(static_cast<std::uint32_t>(lights_.size()));
            lights_.push_back(c);
        }
    }

    LightTree run() {
        const auto count = static_cast<std::uint32_t>(lights_.size());
        tree_.trails.resize(count);
        if (count == 0) return std::move(tree_);
        tree_.nodes.reserve(light_tree_nodes(count));
        tree_.nodes.emplace_back();
        levels_ = std::max(kLightTreeDepth, levels(count));
        build(0, 0, count, 0, 0);
        return std::move(tree_);
    }

private:
    // Levels below a node that a tree of so many lamps needs at least.
    static std::uint32_t levels(std::uint32_t count) { return static_cast<std::uint32_t>(std::bit_width(count - 1)); }

    D3 centre(std::uint32_t light) const { return (lights_[light].low + lights_[light].high) * 0.5; }

    Cluster build(std::uint32_t node, std::uint32_t first, std::uint32_t count, std::uint32_t depth, std::uint32_t trail) {
        if (count == 1) {
            const std::uint32_t light = order_[first];
            tree_.trails[light] = trail;
            write(node, lights_[light], kLightLeaf | light);
            return lights_[light];
        }
        const std::uint32_t half = split(first, count, levels_ - depth - 1);
        const auto child = static_cast<std::uint32_t>(tree_.nodes.size());
        tree_.nodes.resize(tree_.nodes.size() + 2);
        Cluster sum = build(child, first, half, depth + 1, trail);
        sum.add(build(child + 1, first + half, count - half, depth + 1, trail | 1u << depth));
        write(node, sum, child);
        return sum;
    }

    // Orders the lamps of a node by its halves and returns how many the first one has. Neither may need more than
    // `below` levels.
    std::uint32_t split(std::uint32_t first, std::uint32_t count, std::uint32_t below) {
        constexpr int kBins = 12;
        const std::span<std::uint32_t> part(order_.data() + first, count);
        D3 low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300};
        for (std::uint32_t light : part) {
            const D3 c = centre(light);
            low = {std::min(low.x, c.x), std::min(low.y, c.y), std::min(low.z, c.z)};
            high = {std::max(high.x, c.x), std::max(high.y, c.y), std::max(high.z, c.z)};
        }
        const D3 size = high + low * -1.0;
        const double longest = std::max({size.x, size.y, size.z});
        const auto bin_of = [&](std::uint32_t light, int axis) {
            const double x = (along(centre(light), axis) - along(low, axis)) / along(size, axis);
            return std::clamp(static_cast<int>(x * kBins), 0, kBins - 1);
        };
        double best = std::numeric_limits<double>::infinity();
        int best_axis = -1, best_bin = 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (!(along(size, axis) > 0.0)) continue;
            std::array<Cluster, kBins> bins;
            for (std::uint32_t light : part) bins[static_cast<std::size_t>(bin_of(light, axis))].add(lights_[light]);
            std::array<Cluster, kBins> after;  // everything from a bin on
            Cluster rest;
            for (std::size_t b = kBins; b-- > 0;) {
                rest.add(bins[b]);
                after[b] = rest;
            }
            Cluster before;
            for (std::size_t b = 0; b + 1 < kBins; ++b) {
                before.add(bins[b]);
                const Cluster& other = after[b + 1];
                if (before.count == 0 || other.count == 0) continue;
                if (levels(std::max(before.count, other.count)) > below) continue;
                const double cost = (before.cost() + other.cost()) * (longest / along(size, axis));
                if (!(cost < best)) continue;
                best = cost;
                best_axis = axis;
                best_bin = static_cast<int>(b);
            }
        }
        if (best_axis >= 0) {
            const auto middle = std::stable_partition(part.begin(), part.end(),
                                                      [&](std::uint32_t light) { return bin_of(light, best_axis) <= best_bin; });
            return static_cast<std::uint32_t>(middle - part.begin());
        }
        // All in one place, or too many levels: halves of the same number.
        const int axis = longest == size.x ? 0 : longest == size.y ? 1 : 2;
        const std::uint32_t half = count / 2;
        std::nth_element(part.begin(), part.begin() + half, part.end(), [&](std::uint32_t a, std::uint32_t b) {
            const double x = along(centre(a), axis), y = along(centre(b), axis);
            return x != y ? x < y : a < b;
        });
        return half;
    }

    void write(std::uint32_t node, const Cluster& c, std::uint32_t child) {
        LightNode& n = tree_.nodes[node];
        const D3 middle = (c.low + c.high) * 0.5;
        n.middle = narrow(middle);
        // Around the box from where rounding puts the middle.
        const D3 off = wide(n.middle), corner = {std::max(c.high.x - off.x, off.x - c.low.x), std::max(c.high.y - off.y, off.y - c.low.y),
                                                 std::max(c.high.z - off.z, off.z - c.low.z)};
        n.radius = std::max(static_cast<float>(length(corner) * (1.0 + 1e-7)), 1e-6f);
        n.axis = narrow(c.normals.axis);
        n.power = static_cast<float>(c.power);
        const double angle = c.normals.angle + 1e-3;  // for the rounding of whoever computes the normals
        n.cos_normals = angle < kFullTurn ? static_cast<float>(std::cos(angle)) : -1.0f;
        n.cos_edge = static_cast<float>(c.edge_cos);
        n.child = child;
    }

    std::vector<Cluster> lights_;
    std::vector<std::uint32_t> order_;
    std::uint32_t levels_ = 0;
    LightTree tree_;
};

}  // namespace

std::vector<LightBounds> light_bounds(const SceneState& state, const DrawList& list) {
    const std::vector<EmissionProfile> profiles = build_emission_profiles(state);
    std::vector<LightBounds> lights;
    lights.reserve(list.lights.size());
    for (const LightItem& item : list.lights) {
        const DrawInstance& in = list.instances[item.instance];
        const Mesh& mesh = *state.meshes[in.mesh].value->data;
        // Corners move along straight lines from one key to the other, so they stay within a box around both.
        LightBounds l{vec3(1e30f), vec3(-1e30f), vec3(0.0f, 0.0f, 1.0f)};
        std::array<std::array<D3, 2>, 2> edges;
        for (std::size_t key = 0; key < 2; ++key) {
            std::array<Vec3, 3> v;
            for (std::size_t k = 0; k < 3; ++k) {
                const Vec3 p = v[k] = transform_point(key == 0 ? in.transform.open : in.transform.close,
                                                      mesh.positions[mesh.indices[item.primitive * 3 + k]]);
                const float off = ray_offset(max_magnitude(p));  // light samples lie a little in front of the lamp
                l.low = {std::min(l.low.x, p.x - off), std::min(l.low.y, p.y - off), std::min(l.low.z, p.z - off)};
                l.high = {std::max(l.high.x, p.x + off), std::max(l.high.y, p.y + off), std::max(l.high.z, p.z + off)};
            }
            edges[key] = {wide(v[1] - v[0]), wide(v[2] - v[0])};
        }
        // The normal is a quadratic of time. In Bernstein form it is a sum of these three with factors that are not
        // negative, so it stays within any cone around them that is not wider than half of all directions.
        Cone normals;
        for (const D3 n : {cross(edges[0][0], edges[0][1]), cross(edges[0][0], edges[1][1]) + cross(edges[1][0], edges[0][1]),
                           cross(edges[1][0], edges[1][1])})
            if (const double size = length(n); size > 0.0) normals = merge(normals, {n * (1.0 / size), 0.0});
        const bool any = normals.angle < 0.0 || normals.angle > 0.5 * kFullTurn - 1e-3;
        l.axis = narrow(normals.axis);
        l.normal_angle = static_cast<float>(any ? kFullTurn : normals.angle);
        // The curves and bars of a spot only take light away from what is inside of this.
        l.edge_cos = std::clamp(profiles[in.material].falloff_cos, 0.0f, 1.0f);
        l.power = item.pick_pdf;
        lights.push_back(l);
    }
    return lights;
}

LightTree build_light_tree(const std::vector<LightBounds>& lights) { return Builder(lights).run(); }

}  // namespace sora::scene
