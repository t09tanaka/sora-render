// Reuse of the frames before by the path tracing mode, see sora/shared/temporal.h. It works on finished images, once per
// frame, and is the same code for all backends: they only tell what is seen through the middle of each pixel.
#pragma once

#include <memory>
#include <span>
#include <vector>

#include "core/scene.hpp"
#include "sora/shared/temporal.h"
#include "sora/shared/wave_types.h"

namespace sora::hal {

struct RenderConfig;
struct RenderOutput;

// What the camera sees in the middle of the shutter interval: `state` as it is at `time`, from 0 for its shutter open to 1.
struct SeenFrame {
    std::shared_ptr<const scene::SceneState> state;
    float time = 0.0f;
    std::span<const HitItem> hits;  // by pixel; `instance` is that of build_draw_list(), kNoHit for none
};

class TemporalHistory {
public:
    void forget() { state_ = nullptr; }
    // Mixes what the frames before have gathered into the linear, albedo and normal images, unless `config.continues` is false
    // or they have another size, and keeps the result for the next frame. Nobody else ever sees that copy: what a denoiser or
    // a look makes of the image does not come back.
    void accumulate(const RenderConfig& config, const SeenFrame& seen, RenderOutput& out);
    // Memory that it takes for so many pixels.
    static std::uint64_t bytes(std::uint64_t pixels);

private:
    struct View {
        CameraBasis camera;
        LensOptics optics;
    };
    void reproject(const SeenFrame& seen, const View& view, float samples, float exposure);

    std::shared_ptr<const scene::SceneState> state_;  // of the last frame, null without one
    float time_ = 0.0f;
    View view_{};
    std::uint32_t width_ = 0, height_ = 0;
    std::vector<SeenSurface> seen_, next_seen_;
    // Of the last frame by its pixels, and the same by those of the new one.
    std::vector<GatheredLight> light_, old_light_;
    std::vector<GatheredGuides> guides_, old_guides_;
};

}  // namespace sora::hal
