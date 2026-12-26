// The GPU copy of a snapshot: meshes, acceleration structures, instances, materials and lights.
#pragma once

#include <vector>

#include "hal/metal/fast_types.h"
#include "hal/metal/metal_context.hpp"
#include "hal/render_backend.hpp"

namespace sora::hal {

class MetalScene {
public:
    explicit MetalScene(MetalContext& context) : context_(context) {}

    UploadStats upload(const scene::Snapshot& snapshot);

    // Null before the first upload.
    const std::shared_ptr<const scene::SceneState>& state() const { return state_; }
    // Does anything move while the shutter is open? If not, the top level is built without motion,
    // which traverses about 1.5 times faster, and kernels must be the SORA_MOTION = 0 variant.
    bool moving() const { return moving_; }
    // Changes whenever anything but the camera or the environment does.
    std::uint64_t revision() const { return revision_; }
    // Changes when an index into the light list no longer means the same light.
    std::uint64_t light_revision() const { return light_revision_; }
    std::uint32_t light_count() const { return light_count_; }
    // Largest colour component of any light, zero without lights.
    float brightest_light() const { return brightest_light_; }

    void bind_tlas(id<MTLComputeCommandEncoder> encoder, NSUInteger index) const;

    id<MTLBuffer> instances, materials, lights;         // GpuInstance, Material, LightItem
    id<MTLBuffer> light_triangles, light_motion;        // LightTriangle, LightMotion

private:
    struct Mesh {
        std::uint64_t topology_version = 0, points_version = 0;
        id<MTLBuffer> positions, normals, indices;
        id<MTLAccelerationStructure> blas;
    };

    void sync_mesh(const scene::Slot<scene::MeshState>& slot, Mesh& mesh, UploadStats& stats);
    void build_instances(const scene::DrawList& list);
    void build_tlas(const scene::DrawList& list);
    void build_lights(const scene::SceneState& state, const scene::DrawList& list);
    id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor* descriptor);

    MetalContext& context_;
    std::shared_ptr<const scene::SceneState> state_;
    std::vector<Mesh> meshes_;
    std::vector<id<MTLResource>> resident_;
    id<MTLAccelerationStructure> tlas_;
    std::uint32_t light_count_ = 0;
    float brightest_light_ = 0.0f;
    std::uint64_t revision_ = 0, light_revision_ = 0;
    std::vector<LightItem> light_items_;
    bool moving_ = false;
};

}  // namespace sora::hal
