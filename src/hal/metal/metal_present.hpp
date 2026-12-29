// The last step of both integrators: display transform, look, and handing the image to the host.
#pragma once

#include "hal/metal/metal_context.hpp"
#include "hal/metal/metal_types.h"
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

    void prepare();  // compiles the kernels
    // Makes room for an image, not in the memory of one that the host still holds. Returns the buffer the
    // linear image ends up in; an integrator may write its result there and pass the same buffer to encode().
    id<MTLBuffer> allocate(std::uint32_t pixels);
    // What `images` images take, together with what encode() needs.
    static std::uint64_t estimate(const RenderConfig& config, std::uint32_t images);
    // `film` holds the sum of `samples` samples per pixel. The camera matters for optics only.
    void encode(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config, id<MTLBuffer> film,
                std::uint32_t samples, const CameraBasis& camera);
    // Hands over the finished image without copying it; the command buffer must have completed.
    void read(const RenderConfig& config, RenderOutput& out);

private:
    void encode_optics(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config,
                       const PresentParams& display, const CameraBasis& camera);

    id<MTLComputePipelineState> displaying(NSString* kernel, bool standard);  // with or without kFilmStandard

    MetalContext& context_;
    id<MTLComputePipelineState> present_[2];  // [standard]
    id<MTLLibrary> library_;
    id<MTLComputePipelineState> extract_, down_, up_, develop_[2];  // of the optics, compiled when first needed
    id<MTLBuffer> glow_;
    SharedBuffers linear_buffers_, rgba_buffers_;
    std::shared_ptr<SharedBuffers::Buffer> linear_, rgba_;  // of the image being made
    id<MTLBuffer> sums_, lut_;
    std::shared_ptr<const Lut3d> uploaded_lut_;
    std::uint32_t pixels_ = 0;
};

}  // namespace sora::hal
