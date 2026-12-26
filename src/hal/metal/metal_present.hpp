// The last step of both integrators: display transform, look, and handing the image to the host.
#pragma once

#include "hal/metal/metal_context.hpp"
#include "hal/render_backend.hpp"

namespace sora::hal {

class Presenter {
public:
    explicit Presenter(MetalContext& context) : context_(context) {}

    void prepare();  // compiles the kernel
    // Makes room for an image. Returns the buffer the linear image ends up in; an integrator may write
    // its result there and pass the same buffer to encode().
    id<MTLBuffer> allocate(std::uint32_t pixels);
    // `film` holds the sum of `samples` samples per pixel.
    void encode(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config, id<MTLBuffer> film,
                std::uint32_t samples);
    // Copies the finished image; the command buffer must have completed.
    void read(const RenderConfig& config, RenderOutput& out) const;

private:
    MetalContext& context_;
    id<MTLComputePipelineState> pipeline_;
    id<MTLBuffer> linear_, rgba_, sums_, lut_;
    std::shared_ptr<const Lut3d> uploaded_lut_;
    std::uint32_t pixels_ = 0;
};

}  // namespace sora::hal
