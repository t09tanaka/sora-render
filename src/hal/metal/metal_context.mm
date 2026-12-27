#include "hal/metal/metal_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace sora::hal {
namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * kMiB;

std::uint64_t compute_memory_budget(id<MTLDevice> device) {
    const std::uint64_t recommended =
        device.recommendedMaxWorkingSetSize > 0 ? static_cast<std::uint64_t>(device.recommendedMaxWorkingSetSize)
                                                : 8ULL * kGiB;
    const std::uint64_t hard_cap = (recommended / 4ULL) * 3ULL;
    const std::uint64_t default_cap = std::min<std::uint64_t>(recommended / 2ULL, 16ULL * kGiB);
    if (const char* env = std::getenv("SORA_MAX_GPU_MIB"); env && *env) {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(env, &end, 10);
        if (end != env && *end == '\0' && mib > 0 && mib <= (std::numeric_limits<std::uint64_t>::max() / kMiB)) {
            return std::min<std::uint64_t>(static_cast<std::uint64_t>(mib) * kMiB, hard_cap);
        }
    }
    return default_cap;
}

std::string format_gib(std::uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(kGiB));
    return buf;
}

}  // namespace

void metal_failure(const std::string& what, NSError* error) {
    throw std::runtime_error(what + (error ? std::string(": ") + error.localizedDescription.UTF8String : ""));
}

void wait_for(id<MTLCommandBuffer> commands) {
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusError) metal_failure("Metal command buffer failed", commands.error);
}

MetalContext::MetalContext() {
    device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("no Metal device");
    if (!device.supportsRaytracing || !device.supportsPrimitiveMotionBlur ||
        ![device supportsFamily:MTLGPUFamilyMetal3])
        throw std::runtime_error("Metal 3 with ray tracing and motion support is required");
    queue = [device newCommandQueue];
    memory_budget_ = compute_memory_budget(device);
    if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
        for (id<MTLCounterSet> set in device.counterSets)
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamps = set;
}

id<MTLLibrary> MetalContext::compile(const Shader& shader, Math math, bool motion) {
    NSError* error = nil;
    if (const auto binary = shader.compiled[motion]; !binary.empty()) {
        dispatch_data_t data =
            dispatch_data_create(binary.data(), binary.size(), nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
        if (!library) metal_failure("loading the embedded shaders failed", error);
        return library;
    }
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_0;
    options.preprocessorMacros = @{@"SORA_MOTION" : motion ? @1 : @0};
    const bool strict = math == Math::kStrict;
    if (@available(macOS 15.0, *)) {
        options.mathMode = strict ? MTLMathModeSafe : MTLMathModeRelaxed;
        options.mathFloatingPointFunctions =
            strict ? MTLMathFloatingPointFunctionsPrecise : MTLMathFloatingPointFunctionsFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        // The older switch has no setting that honours NaN and still relaxes the rest.
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> library = [device newLibraryWithSource:@(shader.source) options:options error:&error];
    if (!library) metal_failure("shader compilation failed", error);
    return library;
}

id<MTLComputePipelineState> MetalContext::pipeline(id<MTLLibrary> library, NSString* function,
                                                   MTLFunctionConstantValues* constants) {
    NSError* constants_error = nil;
    id<MTLFunction> entry = constants ? [library newFunctionWithName:function
                                                      constantValues:constants
                                                               error:&constants_error]
                                      : [library newFunctionWithName:function];
    if (constants_error) metal_failure(std::string("function ") + function.UTF8String, constants_error);
    if (!entry) throw std::runtime_error(std::string("no kernel named ") + function.UTF8String);
    NSError* error = nil;
    MTLComputePipelineDescriptor* descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = entry;
    descriptor.label = function;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithDescriptor:descriptor
                                                                              options:MTLPipelineOptionNone
                                                                           reflection:nil
                                                                                error:&error];
    if (!state) metal_failure(std::string("pipeline ") + function.UTF8String, error);
    return state;
}

void MetalContext::check_budget(std::uint64_t extra_bytes, const char* context_label) const {
    const std::uint64_t current = static_cast<std::uint64_t>(device.currentAllocatedSize);
    const bool overflow = extra_bytes > std::numeric_limits<std::uint64_t>::max() - current;
    if (overflow || current + extra_bytes > memory_budget_) {
        const std::string prefix = context_label ? std::string(context_label) + ": " : std::string();
        throw std::runtime_error(prefix + "requested GPU memory (" + format_gib(extra_bytes) +
                                 ", current " + format_gib(current) + ") exceeds safety budget (" +
                                 format_gib(memory_budget_) +
                                 "); reduce --spp or resolution, use --mode pt, or raise SORA_MAX_GPU_MIB");
    }
}

id<MTLBuffer> MetalContext::buffer(std::size_t bytes, MTLResourceOptions options) {
    const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 16);
    if (alloc_bytes > static_cast<std::size_t>(device.maxBufferLength)) {
        throw std::runtime_error("Metal buffer request (" + format_gib(alloc_bytes) +
                                 ") exceeds device maxBufferLength (" + format_gib(device.maxBufferLength) + ")");
    }
    check_budget(alloc_bytes, "Metal buffer allocation");
    id<MTLBuffer> result = [device newBufferWithLength:alloc_bytes options:options];
    if (!result) throw std::runtime_error("Metal allocation failed");
    return result;
}

MTLTextureDescriptor* MetalContext::describe(MTLPixelFormat format, NSUInteger width, NSUInteger height,
                                             NSUInteger levels) const {
    MTLTextureDescriptor* d = [MTLTextureDescriptor new];
    d.pixelFormat = format;
    d.width = width;
    d.height = height;
    d.mipmapLevelCount = levels;
    d.storageMode = MTLStorageModeShared;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if (!device.hasUnifiedMemory) d.storageMode = MTLStorageModeManaged;  // graphics cards cannot share textures
#pragma clang diagnostic pop
    d.usage = MTLTextureUsageShaderRead;
    return d;
}

std::uint64_t MetalContext::buffer_size(std::uint64_t bytes) {
    constexpr std::uint64_t kPage = 16384;  // no buffer shares one
    return (std::max<std::uint64_t>(bytes, 1) + kPage - 1) / kPage * kPage;
}

std::uint64_t MetalContext::texture_size(MTLPixelFormat format, NSUInteger width, NSUInteger height,
                                         NSUInteger levels) const {
    return [device heapTextureSizeAndAlignWithDescriptor:describe(format, width, height, levels)].size;
}

id<MTLTexture> MetalContext::texture(MTLPixelFormat format, NSUInteger width, NSUInteger height, NSUInteger levels) {
    check_budget(texture_size(format, width, height, levels), "Metal texture allocation");
    id<MTLTexture> result = [device newTextureWithDescriptor:describe(format, width, height, levels)];
    if (!result) throw std::runtime_error("Metal texture allocation failed");
    return result;
}

void MetalContext::track_memory() { peak_bytes_ = std::max<std::uint64_t>(peak_bytes_, device.currentAllocatedSize); }

void GpuTimer::begin(MetalContext& context, std::size_t max_encoders) {
    labels_.clear();
    if (!context.timestamps || samples_.sampleCount >= max_encoders * 2) return;
    MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = context.timestamps;
    d.sampleCount = max_encoders * 2;
    d.storageMode = MTLStorageModeShared;
    samples_ = [context.device newCounterSampleBufferWithDescriptor:d error:nil];
}

id<MTLComputeCommandEncoder> GpuTimer::encoder(id<MTLCommandBuffer> commands, int label, MTLDispatchType type) {
    MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
    pass.dispatchType = type;
    const NSUInteger index = labels_.size() * 2;
    if (samples_) {
        pass.sampleBufferAttachments[0].sampleBuffer = samples_;
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = index;
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = index + 1;
    }
    labels_.push_back(label);
    return [commands computeCommandEncoderWithDescriptor:pass];
}

void GpuTimer::collect(id<MTLCommandBuffer> commands, double* totals) const {
    if (labels_.empty()) return;
    const double total = (commands.GPUEndTime - commands.GPUStartTime) * 1e3;
    if (!samples_) {
        totals[labels_[0]] += total;
        return;
    }
    NSData* data = [samples_ resolveCounterRange:NSMakeRange(0, labels_.size() * 2)];
    const auto* ticks = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    if (!ticks || data.length < labels_.size() * 2 * sizeof(MTLCounterResultTimestamp)) return;
    // GPU ticks have no documented unit; calibrate them against the command buffer's own duration.
    const double span = static_cast<double>(ticks[labels_.size() * 2 - 1].timestamp - ticks[0].timestamp);
    if (span <= 0.0) return;
    const double ms_per_tick = total / span;
    for (std::size_t i = 0; i < labels_.size(); ++i)
        if (ticks[i * 2 + 1].timestamp > ticks[i * 2].timestamp)
            totals[labels_[i]] +=
                static_cast<double>(ticks[i * 2 + 1].timestamp - ticks[i * 2].timestamp) * ms_per_tick;
}

}  // namespace sora::hal
