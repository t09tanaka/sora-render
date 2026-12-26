#include "hal/metal/metal_present.hpp"

#include <cmath>

#include "hal/metal/metal_types.h"
#include "present_source.h"

namespace sora::hal {

void Presenter::prepare() {
    if (pipeline_) return;
    pipeline_ = context_.pipeline(context_.compile(kPresentSource, MetalContext::Math::kStrict), @"present");
    lut_ = context_.buffer(sizeof(Vec3), MTLResourceStorageModeShared);  // something to bind when there is none
}

id<MTLBuffer> Presenter::allocate(std::uint32_t pixels) {
    if (pixels > pixels_) {
        linear_ = context_.buffer(pixels * sizeof(Vec3), MTLResourceStorageModeShared);
        rgba_ = context_.buffer(std::size_t{pixels} * 4, MTLResourceStorageModeShared);
        sums_ = context_.buffer((pixels / kGroupSize + 1) * sizeof(float), MTLResourceStorageModeShared);
        pixels_ = pixels;
    }
    return linear_;
}

void Presenter::encode(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config, id<MTLBuffer> film,
                       std::uint32_t samples) {
    PresentParams p{};
    p.exposure_scale = std::exp2(config.exposure_ev);
    p.samples = static_cast<float>(samples);
    p.grain = config.look.grain;
    p.seed = config.seed;
    p.width = config.width;
    p.height = config.height;
    if (const auto& lut = config.look.lut) {
        if (lut != uploaded_lut_) {
            lut_ = context_.shared_buffer(lut->table);
            uploaded_lut_ = lut;
        }
        p.lut_size = lut->size;
        p.lut_min = lut->domain_min;
        p.lut_max = lut->domain_max;
    }
    [encoder setComputePipelineState:pipeline_];
    [encoder setBytes:&p length:sizeof p atIndex:0];
    [encoder setBuffer:film offset:0 atIndex:1];
    [encoder setBuffer:linear_ offset:0 atIndex:2];
    [encoder setBuffer:rgba_ offset:0 atIndex:3];
    [encoder setBuffer:sums_ offset:0 atIndex:4];
    [encoder setBuffer:lut_ offset:0 atIndex:5];
    [encoder setThreadgroupMemoryLength:kGroupSize * sizeof(float) atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(NSUInteger{config.width} * config.height, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
}

void Presenter::read(const RenderConfig& config, RenderOutput& out) const {
    const std::size_t pixels = std::size_t{config.width} * config.height;
    const Vec3* linear = static_cast<const Vec3*>(linear_.contents);
    const std::uint8_t* rgba = static_cast<const std::uint8_t*>(rgba_.contents);
    const float* sums = static_cast<const float*>(sums_.contents);
    out.width = config.width;
    out.height = config.height;
    out.linear.assign(linear, linear + pixels);
    out.rgba8.assign(rgba, rgba + pixels * 4);
    double sum = 0.0;
    for (std::size_t group = 0; group * kGroupSize < pixels; ++group) sum += sums[group];
    out.stats.mean_luminance = sum / static_cast<double>(pixels);
}

}  // namespace sora::hal
