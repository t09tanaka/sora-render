// The fast integrator: reservoir resampling, a few paths per pixel and a spatiotemporal denoiser.
// Kernels: fast_common.metal, fast_light.metal, fast_filter.metal; settings: fast_types.h.
#pragma once

#include <map>

#include "hal/metal/metal_context.hpp"
#include "hal/metal/metal_present.hpp"
#include "hal/metal/metal_scene.hpp"

namespace sora::hal {

class FastRenderer {
public:
    explicit FastRenderer(MetalContext& context) : context_(context) {}

    // Compiles the kernels for scenes that move within the shutter, or that do not, and that have these features, see
    // scene::features(). render() is for the same scene. If either throws, the next call starts over: nothing half finished
    // is kept.
    void prepare(bool moving, std::uint32_t features);
    void render(const RenderConfig& config, const MetalScene& scene, Presenter& presenter, RenderStats& stats);
    // What render() needs for itself, for scenes with these features.
    static std::uint64_t estimate(const RenderConfig& config, std::uint32_t features, std::uint64_t instances);

private:
    // Buffers that survive from one frame to the next, in pairs that swap roles.
    struct Frame {
        id<MTLBuffer> surfaces, reservoirs, direct, diffuse_history, specular_history, counts, nearness, signals, needed;
    };

    // The same for what only some scenes need.
    struct Look {
        id<MTLBuffer> looks, points, veil_history;
    };

    // Changes nothing if it throws.
    void allocate(std::uint32_t width, std::uint32_t height, std::uint32_t spp);
    void allocate_looks(std::uint32_t pixels);
    float brightest_extra(const scene::SceneState& state);
    void track_instances(const MetalScene& scene, bool history, bool same);
    FastParams make_params(const RenderConfig& config, const MetalScene& scene, bool history, bool same,
                           bool known_light) const;
    void bind(const MetalScene& scene);

    MetalContext& context_;
    id<MTLLibrary> libraries_[3][2];  // [plain, with normal maps, the sun or spots, with layers as well][moving]
    std::map<std::pair<bool, std::uint32_t>, std::vector<id<MTLComputePipelineState>>> kernels_;  // by that and the features
    std::uint32_t features_ = 0;  // of the scene
    Frame frames_[2];
    std::uint32_t current_ = 0;
    id<MTLBuffer> params_, bindings_, counters_;
    id<MTLBuffer> tracks_;
    id<MTLBuffer> slots_, names_, extra_ranges_, rays_[2], hits_, shadow_rays_, direct_rays_, means_, sum_nearness_;
    id<MTLBuffer> tiles_, history_limits_, guides_, lobes_, scratch_signals_, deviations_[2], samples_, edges_, marks_, linear_;
    std::vector<id<MTLResource>> resources_;  // all of the above
    std::uint32_t pixels_ = 0, tile_count_ = 0, layers_ = 0;  // what the buffers have room for
    std::uint64_t slot_count_ = 0;
    Look looks_[2];
    id<MTLBuffer> veil_[2];
    std::vector<id<MTLResource>> look_resources_;  // these
    std::uint32_t look_pixels_ = 0, point_pixels_ = 0, veil_pixels_ = 0;
    std::map<std::shared_ptr<const scene::TextureDesc>, float> brightest_texels_;  // of the textures that shine
    float brightest_extra_ = 0.0f;
    GpuTimer timer_;

    // The sequence being rendered.
    std::uint32_t sequence_seed_ = 0, frame_ = 0, first_sample_ = 0, previous_spp_ = 0;
    // Its latest frame.
    bool has_history_ = false;
    std::uint32_t previous_max_bounces_ = 0;
    bool previous_denoise_ = false;
    std::uint32_t previous_features_ = 0;
    CameraBasis previous_camera_{};
    float previous_signal_scale_ = 1.0f;
    std::uint32_t width_ = 0, height_ = 0;
    std::shared_ptr<const scene::SceneState> state_;
    std::uint64_t light_revision_ = 0;
    id<MTLBuffer> previous_transforms_;  // PreviousTransform of every instance
    bool still_ = false;                 // they equal the current ones
    std::uint32_t quiet_frames_ = 0;     // since anything but the camera has changed
};

}  // namespace sora::hal
