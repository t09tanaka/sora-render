// When to rebuild the acceleration structure of a mesh whose points move. Refitting keeps its tree and only moves the
// boxes, which takes a fraction of the time, but the more the shape changes, the more the boxes overlap and the slower
// rays get. Nothing tells how good a structure of the graphics driver is, so a few hundred vertices stand for the mesh.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "core/scene.hpp"

namespace sora::hal {

// A sample of a mesh as it was when its structure was built. Making and asking it takes the same time for any number of
// triangles.
class RefitProxy {
public:
    explicit RefitProxy(const scene::Mesh& mesh);
    // About how many times as long rays take through the structure, refitted to these positions of the same vertices, as
    // through a new one. At least one, and one after moving or scaling all of it evenly, up to rounding.
    double slowdown(const std::vector<Vec3>& positions) const;

    struct Box {
        Vec3 low, high;
    };
    struct Node {
        std::uint32_t box;          // of a leaf
        std::int32_t left, right;   // of an inner node, else -1
    };

private:
    using Cluster = std::array<std::uint32_t, 12>;  // the outermost vertices in six directions and their opposites
    using Leaf = std::array<std::uint32_t, 12>;     // the corners of four neighbouring triangles

    std::vector<Box> cluster_boxes(const std::vector<Vec3>& positions) const;
    double leaf_bloat(const std::vector<Vec3>& positions) const;

    std::vector<Cluster> clusters_;  // up to 32 that share the mesh evenly
    std::vector<Node> tree_;         // over the clusters; the last node is the root
    std::vector<Leaf> leaves_;       // up to 128
    double leaf_bloat_ = 0.0;        // leaf_bloat() of the mesh as it was
};

// Time that `rays` lose in a structure with this slowdown, in milliseconds.
double refit_excess_ms(double slowdown, std::uint64_t rays);
// Has the time lost since the last rebuild, including that which is about to be lost, reached what a rebuild would cost
// on top of a refit? Then the total never exceeds about twice that of the best schedule in hindsight. All of this comes
// from counts and not from clocks, so the same frames always get the same structures.
bool rebuild_is_due(double excess_ms, std::uint64_t triangles);

}  // namespace sora::hal
