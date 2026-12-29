#include "hal/metal/metal_present.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "hal/metal/metal_types.h"
#include "present_shader.h"
#include "sora/shared/optics.h"
#include "sora/shared/tonemap.h"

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
    if (library_) return;
    lut_ = context_.buffer(sizeof(Vec3), MTLResourceStorageModeShared);  // something to bind when there is none
    library_ = context_.compile(kPresentShader, MetalContext::Math::kStrict);
    present_[false] = displaying(@"present", false);
}

id<MTLComputePipelineState> Presenter::displaying(NSString* kernel, bool standard) {
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&standard type:MTLDataTypeBool atIndex:kConstantStandard];
    return context_.pipeline(library_, kernel, constants);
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

namespace {

// Vec3 of all levels of the glow, and one to bind when there is none.
std::size_t glow_texels(const RenderConfig& config) {
    std::size_t texels = 1;
    if (config.look.bloom > 0.0f || config.look.halation > 0.0f)
        for (u32 k = 0; k < glow_levels(config.height); ++k)
            texels += std::size_t{glow_side(config.width, k)} * glow_side(config.height, k);
    return texels;
}

}  // namespace

std::uint64_t Presenter::estimate(const RenderConfig& config, std::uint32_t images) {
    const std::uint64_t pixels = std::uint64_t{config.width} * config.height;
    std::uint64_t sum = images * (MetalContext::buffer_size(pixels * sizeof(Vec3)) + MetalContext::buffer_size(pixels * 4)) +
                        MetalContext::buffer_size((pixels / kGroupSize + 1) * sizeof(float));
    if (has_optics(config.look)) sum += MetalContext::buffer_size(glow_texels(config) * sizeof(Vec3));
    if (config.look.lut) sum += MetalContext::buffer_size(config.look.lut->table.size() * sizeof(config.look.lut->table[0]));
    return sum;
}

void Presenter::encode(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config, id<MTLBuffer> film,
                       std::uint32_t samples, const CameraBasis& camera) {
    PresentParams p{};
    p.exposure_scale = std::exp2(config.exposure_ev);
    p.samples = static_cast<float>(samples);
    p.grain = config.look.grain;
    p.seed = config.seed;
    p.film = config.look.film;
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
    const bool standard = config.look.film == kFilmStandard;
    if (!present_[standard]) present_[standard] = displaying(@"present", standard);
    [encoder setComputePipelineState:present_[standard]];
    [encoder setBytes:&p length:sizeof p atIndex:0];
    [encoder setBuffer:film offset:0 atIndex:1];
    [encoder setBuffer:linear_->metal offset:0 atIndex:2];
    [encoder setBuffer:rgba_->metal offset:0 atIndex:3];
    [encoder setBuffer:sums_ offset:0 atIndex:4];
    [encoder setBuffer:lut_ offset:0 atIndex:5];
    [encoder setThreadgroupMemoryLength:kGroupSize * sizeof(float) atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(NSUInteger{config.width} * config.height, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
    if (!has_optics(config.look)) return;
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_optics(encoder, config, p, camera);
}

void Presenter::encode_optics(id<MTLComputeCommandEncoder> encoder, const RenderConfig& config,
                              const PresentParams& display, const CameraBasis& camera) {
    if (!extract_) {
        extract_ = context_.pipeline(library_, @"optics_extract");
        down_ = context_.pipeline(library_, @"optics_down");
        up_ = context_.pipeline(library_, @"optics_up");
    }
    const bool standard = config.look.film == kFilmStandard;
    if (!develop_[standard]) develop_[standard] = displaying(@"develop", standard);
    const Look& look = config.look;
    const bool glow = look.bloom > 0.0f || look.halation > 0.0f;
    const OpticsParams o{look.bloom,
                         look.bloom_threshold,
                         look.halation,
                         look.vignette,
                         look.chromatic_aberration,
                         length(camera.right),
                         length(camera.up),
                         glow ? glow_levels(config.height) : 0u,
                         config.width,
                         config.height,
                         0u,
                         0u};
    const std::size_t texels = glow_texels(config);
    if (!glow_ || glow_.length < texels * sizeof(Vec3))
        glow_ = context_.buffer(texels * sizeof(Vec3), MTLResourceStorageModePrivate);

    const auto run = [&](id<MTLComputePipelineState> state, MTLSize size) {
        [encoder setComputePipelineState:state];
        [encoder dispatchThreads:size threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    const auto level_size = [&](u32 k) { return MTLSizeMake(glow_side(o.width, k), glow_side(o.height, k), 1); };
    if (o.levels > 0) {
        // The LUT stays at index 5, which the glow kernels do not use.
        [encoder setBytes:&o length:sizeof o atIndex:0];
        [encoder setBuffer:linear_->metal offset:0 atIndex:1];
        [encoder setBuffer:glow_ offset:0 atIndex:2];
        run(extract_, level_size(0));
        for (u32 k = 1; k < o.levels; ++k) {
            [encoder setBytes:&k length:sizeof k atIndex:3];
            run(down_, level_size(k));
        }
        for (u32 k = o.levels - 1; k-- > 0;) {
            [encoder setBytes:&k length:sizeof k atIndex:3];
            run(up_, level_size(k));
        }
    }
    // The LUT is still bound at index 5.
    [encoder setBytes:&display length:sizeof display atIndex:0];
    [encoder setBytes:&o length:sizeof o atIndex:1];
    [encoder setBuffer:linear_->metal offset:0 atIndex:2];
    [encoder setBuffer:glow_ offset:0 atIndex:3];
    [encoder setBuffer:rgba_->metal offset:0 atIndex:4];
    [encoder setComputePipelineState:develop_[standard]];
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
