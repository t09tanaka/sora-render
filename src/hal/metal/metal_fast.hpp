// The fast integrator: reservoir resampling, a few paths per pixel and a spatiotemporal denoiser.
// Kernels: fast_common.metal, fast_light.metal, fast_filter.metal; settings: fast_types.h.
#pragma once

#include "hal/metal/metal_context.hpp"
#include "hal/metal/metal_present.hpp"
#include "hal/metal/metal_scene.hpp"

namespace sora::hal {

class FastRenderer {
public:
    explicit FastRenderer(MetalContext& context) : context_(context) {}

    // Compiles the kernels for scenes that move within the shutter, or that do not.
    void prepare(bool moving);
    void render(const RenderConfig& config, const MetalScene& scene, Presenter& presenter, RenderStats& stats);

private:
    struct Pipelines {
        id<MTLComputePipelineState> gbuffer, mark_lights, reservoirs, spatial, direct;
        id<MTLComputePipelineState> prepare_paths, top_up, prepare_extra, scatter, scatter_extra;
        id<MTLComputePipelineState> prepare_bounce, trace, bounce, shadow, collect;
        id<MTLComputePipelineState> change, history_limit, temporal, variance, wavelet;
        id<MTLComputePipelineState> resolve, prepare_edges, edges;
    };
    // Buffers that survive from one frame to the next, in pairs that swap roles.
    struct Frame {
        id<MTLBuffer> positions, identities, reservoirs, history, demand;
    };

    void allocate(std::uint32_t width, std::uint32_t height, std::uint32_t spp);
    void track_instances(const MetalScene& scene, bool history);
    FastParams make_params(const RenderConfig& config, const MetalScene& scene, bool history) const;
    void bind(const MetalScene& scene);
    // One round of samples, from their first scattered rays to the sums of their pixels.
    void encode_paths(id<MTLComputeCommandEncoder> encoder, const Pipelines& pipes, const FastParams& f, FastPass pass);

    MetalContext& context_;
    Pipelines pipelines_[2];  // [moving]
    Frame frames_[2];
    std::uint32_t current_ = 0;
    id<MTLBuffer> params_, bindings_, counters_;
    id<MTLBuffer> surface_materials_, motion_, tracks_, initial_reservoirs_;
    id<MTLBuffer> slots_, extra_ranges_, rays_[2], hits_, shadow_rays_, sums_;
    id<MTLBuffer> tiles_, history_limits_, guides_, signals_[2], edges_, marks_, linear_;
    std::vector<id<MTLResource>> resources_;  // all of the above
    std::uint32_t pixels_ = 0, tile_count_ = 0, spp_ = 0;  // what the buffers have room for
    GpuTimer timer_;

    // The sequence being rendered.
    std::uint32_t sequence_seed_ = 0, frame_ = 0, first_sample_ = 0;
    // Its latest frame.
    bool has_history_ = false;
    CameraBasis previous_camera_{};
    std::uint32_t width_ = 0, height_ = 0;
    std::shared_ptr<const scene::SceneState> state_;
    std::uint64_t revision_ = 0, light_revision_ = 0;
    id<MTLBuffer> previous_transforms_;  // PreviousTransform of every instance
    bool still_ = false;                 // they equal the current ones
};

}  // namespace sora::hal
