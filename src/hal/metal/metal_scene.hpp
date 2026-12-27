// The GPU copy of a snapshot: meshes, acceleration structures, instances, materials and lights.
#pragma once

#include <vector>

#include "core/baked_texture.hpp"
#include "hal/metal/fast_types.h"
#include "hal/metal/metal_context.hpp"
#include "hal/render_backend.hpp"

namespace sora::hal {

class MetalScene {
public:
    explicit MetalScene(MetalContext& context) : context_(&context) {}

    // Changes nothing if it throws.
    UploadStats upload(const scene::Snapshot& snapshot);
    // Fills in what a scene takes: textures, geometry, acceleration_structures and updates.
    void estimate(const scene::SceneState& state, const std::vector<std::uint32_t>& deforming, MemoryEstimate& sum) const;

    // Null before the first upload.
    const std::shared_ptr<const scene::SceneState>& state() const { return state_; }
    // Does anything move while the shutter is open? If not, the top level is built without motion,
    // which traverses about 1.5 times faster, and kernels must be the SORA_MOTION = 0 variant.
    bool moving() const { return moving_; }
    // Changes when an index into the light list no longer means the same light.
    std::uint64_t light_revision() const { return light_revision_; }
    std::uint32_t light_count() const { return light_count_; }
    // Largest colour component of any light, zero without lights.
    float brightest_light() const { return brightest_light_; }

    void bind_tlas(id<MTLComputeCommandEncoder> encoder, NSUInteger index) const;

    id<MTLBuffer> instances, materials, lights;  // GpuInstance, Material, LightItem
    id<MTLBuffer> light_triangles, light_table;  // LightTriangle, AliasEntry
    id<MTLBuffer> light_motion;                  // LightMotion
    id<MTLBuffer> textures;                      // GpuTexture, by scene::TextureViews

    // Only the path tracing mode uses these.
    SkyLights sky{};
    id<MTLBuffer> sky_table, profiles;  // SkyTexel, EmissionProfile

private:
    struct Mesh {
        std::uint64_t topology_version = 0, points_version = 0;
        id<MTLBuffer> positions, normals, uvs, indices;
        id<MTLAccelerationStructure> blas;
    };

    struct Texture {
        scene::TextureView source;
        id<MTLTexture> image, spread;  // nil without a source; the second one only of normal maps
        GpuTexture gpu;
    };

    // What a light is, whatever else is drawn before it.
    struct LightKey {
        std::uint32_t slot, generation;  // of the instance
        std::uint64_t topology_version;  // of its mesh
        std::uint32_t primitive;
        friend bool operator==(const LightKey&, const LightKey&) = default;
    };

    void replace(const scene::Snapshot& snapshot, UploadStats& stats);
    void sync_mesh(const scene::Slot<scene::MeshState>& slot, Mesh& mesh, UploadStats& stats);
    void sync_textures(const std::vector<scene::TextureView>& views, UploadStats& stats);
    void sync_sky(const scene::SceneState& state, const scene::DrawList& list);
    void build_instances(const scene::DrawList& list);
    void build_tlas(const scene::DrawList& list);
    void build_lights(const scene::SceneState& state, const scene::DrawList& list);
    id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor* descriptor);

    MetalContext* context_;
    std::shared_ptr<const scene::SceneState> state_;
    std::vector<Mesh> meshes_;
    std::vector<Texture> textures_;
    std::shared_ptr<const scene::TextureDesc> sky_source_;  // of the table
    double sky_integral_ = 0.0;
    std::vector<id<MTLResource>> resident_;
    id<MTLAccelerationStructure> tlas_;
    std::uint32_t light_count_ = 0;
    float brightest_light_ = 0.0f;
    std::uint64_t light_revision_ = 0;
    std::vector<LightKey> light_keys_;
    bool moving_ = false;
};

}  // namespace sora::hal
