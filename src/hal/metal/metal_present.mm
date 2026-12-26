#include "hal/metal/metal_present.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "hal/metal/metal_types.h"
#include "present_shader.h"

namespace sora::hal {

std::shared_ptr<SharedBuffers::Buffer> SharedBuffers::take(MetalContext& context, std::size_t bytes) {
    const auto unused = [](const std::shared_ptr<Buffer>& b) { return b.use_count() == 1; };
    std::erase_if(all_, [&](const auto& b) { return unused(b) && b->metal.length < bytes; });
    auto found = std::find_if(all_.begin(), all_.end(), unused);
    if (found == all_.end())
        found = all_.insert(all_.end(), std::make_shared<Buffer>(context.buffer(bytes, MTLResourceStorageModeShared)));
    // The last one to look at it may have been another thread, which must be done reading.
    std::atomic_thread_fence(std::memory_order_acquire);
    return *found;
}

void Presenter::prepare() {
    if (pipeline_) return;
    lut_ = context_.buffer(sizeof(Vec3), MTLResourceStorageModeShared);  // something to bind when there is none
    pipeline_ = context_.pipeline(context_.compile(kPresentShader, MetalContext::Math::kStrict), @"present");
}

id<MTLBuffer> Presenter::allocate(std::uint32_t pixels) {
    linear_.reset();
    rgba_.reset();
    linear_ = linear_buffers_.take(context_, pixels * sizeof(Vec3));
    rgba_ = rgba_buffers_.take(context_, std::size_t{pixels} * 4);
    if (pixels > pixels_) {
        sums_ = context_.buffer((pixels / kGroupSize + 1) * sizeof(float), MTLResourceStorageModeShared);
        pixels_ = pixels;
    }
    return linear_->metal;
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
    [encoder setBuffer:linear_->metal offset:0 atIndex:2];
    [encoder setBuffer:rgba_->metal offset:0 atIndex:3];
    [encoder setBuffer:sums_ offset:0 atIndex:4];
    [encoder setBuffer:lut_ offset:0 atIndex:5];
    [encoder setThreadgroupMemoryLength:kGroupSize * sizeof(float) atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(NSUInteger{config.width} * config.height, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
}

void Presenter::read(const RenderConfig& config, RenderOutput& out) {
    const std::size_t pixels = std::size_t{config.width} * config.height;
    const float* sums = static_cast<const float*>(sums_.contents);
    out.width = config.width;
    out.height = config.height;
    Vec3* linear = static_cast<Vec3*>(linear_->metal.contents);
    std::uint8_t* rgba = static_cast<std::uint8_t*>(rgba_->metal.contents);
    out.linear.share({std::move(linear_), linear}, pixels);
    out.rgba8.share({std::move(rgba_), rgba}, pixels * 4);
    double sum = 0.0;
    for (std::size_t group = 0; group * kGroupSize < pixels; ++group) sum += sums[group];
    out.stats.mean_luminance = sum / static_cast<double>(pixels);
}

}  // namespace sora::hal
