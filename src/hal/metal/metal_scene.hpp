// The GPU copy of a snapshot: meshes, acceleration structures, instances, materials and lights.
#pragma once

#include <vector>

#include "core/baked_texture.hpp"
#include "hal/metal/fast_types.h"
#include "hal/metal/metal_context.hpp"
#include "hal/refit_schedule.hpp"
#include "hal/render_backend.hpp"

namespace sora::hal {

// Low above high if there is nothing in it.
struct Bounds {
    Vec3 low = vec3(1e30f), high = vec3(-1e30f);
};

class MetalScene {
public:
    explicit MetalScene(MetalContext& context) : context_(&context) {}

    // Changes nothing if it throws. Only if the GPU itself fails while it changes a structure in place, the scene is empty
    // afterwards.
    UploadStats upload(const scene::Snapshot& snapshot);
    // Fills in what a scene takes: textures, geometry, acceleration_structures and updates.
    void estimate(const scene::SceneState& state, const MemoryDemand& demand, MemoryEstimate& sum) const;

    // What sync_apart() takes on top of that, zero for a scene whose apart() is false.
    std::uint64_t apart_bytes(const scene::SceneState& state) const;

    // The next `poses` uploads show the same meshes at times close to each other, and the first of them is in the middle.
    void begin_interval(std::uint32_t poses) { poses_ahead_ = poses; }
    // How many rays each of these poses is likely to get: as many as the last.
    void expect_rays(std::uint64_t rays) { rays_ = rays; }

    // Null before the first upload.
    const std::shared_ptr<const scene::SceneState>& state() const { return state_; }
    // Does anything move while the shutter is open? If not, the top level is built without motion,
    // which traverses about 1.5 times faster, and kernels must be the SORA_MOTION = 0 variant.
    bool moving() const { return moving_; }
    // Does so little move that the path tracing mode should ask for two structures instead, one for what moves and one,
    // without motion, for the rest? sync_apart() builds them, unless they are there. Instances have the same number in
    // either, as their user ID.
    bool apart() const { return apart_; }
    void sync_apart();
    id<MTLAccelerationStructure> still_tlas() const { return still_tlas_; }  // nil without sync_apart()
    const Bounds& moving_box() const { return moving_box_; }                 // around what moves, while the shutter is open
    // Changes when an index into the light list no longer means the same light.
    std::uint64_t light_revision() const { return light_revision_; }
    std::uint32_t light_count() const { return light_count_; }
    // Largest colour component of any light, zero without lights.
    float brightest_light() const { return brightest_light_; }

    // Around all panes while the shutter is open.
    const Bounds& panes() const { return panes_; }

    // `apart`: the structure of what moves, next to still_tlas().
    void bind_tlas(id<MTLComputeCommandEncoder> encoder, NSUInteger index, bool apart = false) const;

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
        // Only of a mesh whose points have moved, which has a structure that can be refitted: the mesh as it was when that
        // was built, and what the refits since then have cost.
        std::shared_ptr<const RefitProxy> proxy;
        double excess_ms = 0.0;
    };

    struct Build {
        MTLAccelerationStructureDescriptor* descriptor;
        id<MTLAccelerationStructure> structure;
        id<MTLBuffer> scratch;  // nil if none is needed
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
    template <typename Wanted>
    static Bounds bound(const scene::SceneState& state, const scene::DrawList& list, Wanted wanted);
    void list_resident();
    void build_instances(const scene::DrawList& list);
    MTLInstanceAccelerationStructureDescriptor* describe_tlas(const scene::SceneState& state, const scene::DrawList& list,
                                                              const std::vector<std::uint32_t>& part, bool motion);
    void build_lights(const scene::SceneState& state, const scene::DrawList& list);
    Build allocate(MTLAccelerationStructureDescriptor* descriptor);
    void run(const Build& build);
    void run_refits(UploadStats& stats);

    MetalContext* context_;
    std::shared_ptr<const scene::SceneState> state_;
    std::vector<Mesh> meshes_;
    std::vector<Texture> textures_;
    std::vector<Build> refits_;  // that replace() has yet to run
    bool changed_in_place_ = false;
    std::uint32_t poses_ahead_ = 1;
    std::uint64_t rays_ = 0;
    std::shared_ptr<const scene::TextureDesc> sky_source_;  // of the table
    double sky_integral_ = 0.0;
    std::vector<id<MTLResource>> resident_;
    id<MTLAccelerationStructure> tlas_, moving_tlas_, still_tlas_;
    std::uint32_t light_count_ = 0;
    float brightest_light_ = 0.0f;
    std::uint64_t light_revision_ = 0;
    std::vector<LightKey> light_keys_;
    bool moving_ = false, apart_ = false;
    Bounds panes_, moving_box_;
};

}  // namespace sora::hal
