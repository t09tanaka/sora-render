// The last step of both integrators: display transform, look, and handing the image to the host.
#pragma once

#include "hal/metal/metal_context.hpp"
#include "hal/render_backend.hpp"

namespace sora::hal {

// Buffers that the host may keep looking at. One is used again when nobody does any more.
class SharedBuffers {
public:
    struct Buffer {
        id<MTLBuffer> metal;
    };
    std::shared_ptr<Buffer> take(MetalContext& context, std::size_t bytes);

private:
    std::vector<std::shared_ptr<Buffer>> all_;
};

class Presenter {
public:
    explicit Presenter(MetalContext& context) : context_(context) {}

    void prepare();  // compiles the kernel
    // Makes room for an image, not in the memory of one that the host still holds. Returns the buffer the
    // linear image ends up in; an integrator may write its result there and pass the same buffer to encode().
    id<MTLBuffer> allocate(std::uint32_t pixels);
    // `film` holds the sum of `samples` samples per pixel.
    void encode(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config, id<MTLBuffer> film,
                std::uint32_t samples);
    // Hands over the finished image without copying it; the command buffer must have completed.
    void read(const RenderConfig& config, RenderOutput& out);

private:
    MetalContext& context_;
    id<MTLComputePipelineState> pipeline_;
    SharedBuffers linear_buffers_, rgba_buffers_;
    std::shared_ptr<SharedBuffers::Buffer> linear_, rgba_;  // of the image being made
    id<MTLBuffer> sums_, lut_;
    std::shared_ptr<const Lut3d> uploaded_lut_;
    std::uint32_t pixels_ = 0;
};

}  // namespace sora::hal
