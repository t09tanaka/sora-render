// Device, queue, shader compilation, buffers and GPU timing: the Metal plumbing both integrators
// share. Objective-C++ with ARC.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace sora::hal {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

[[noreturn]] void metal_failure(const std::string& what, NSError* error);
void wait_for(id<MTLCommandBuffer> commands);  // throws if the commands failed

// Kernels as the build embeds them, see cmake/EmbedShader.cmake.
struct Shader {
    const char* source;
    // Compiled for SORA_MOTION = 0 and 1. Empty unless the build was told to do so.
    std::span<const unsigned char> compiled[2];
};

class MetalContext {
public:
    MetalContext();

    enum class Math {
        kStrict,   // IEEE semantics, comparable bit for bit with the CPU backend up to libm
        kRelaxed,  // may reassociate and fuse, but still honours NaN and infinity
    };
    // `motion` is the value of the macro SORA_MOTION.
    id<MTLLibrary> compile(const Shader& shader, Math math, bool motion = false);
    // `constants` stays nil for functions without function constants.
    id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString* function,
                                         MTLFunctionConstantValues* constants = nil);

    id<MTLBuffer> buffer(std::size_t bytes, MTLResourceOptions options);
    // For the CPU to fill and kernels to read; counts against the memory budget like a buffer.
    id<MTLTexture> texture(MTLPixelFormat format, NSUInteger width, NSUInteger height, NSUInteger levels);
    // What they take, for estimates.
    static std::uint64_t buffer_size(std::uint64_t bytes);
    std::uint64_t texture_size(MTLPixelFormat format, NSUInteger width, NSUInteger height, NSUInteger levels) const;
    template <class T>
    id<MTLBuffer> shared_buffer(const std::vector<T>& data) {
        id<MTLBuffer> result = buffer(data.size() * sizeof(T), MTLResourceStorageModeShared);
        if (!data.empty()) std::memcpy(result.contents, data.data(), data.size() * sizeof(T));
        return result;
    }

    // Throws before allocating if adding `extra_bytes` would exceed the GPU memory budget.
    void check_budget(std::uint64_t extra_bytes, const char* context_label = nullptr) const;
    std::uint64_t memory_budget() const { return memory_budget_; }

    void track_memory();
    std::uint64_t peak_bytes() const { return peak_bytes_; }

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCounterSet> timestamps;  // nil when the device cannot sample stage boundaries

private:
    MTLTextureDescriptor* describe(MTLPixelFormat format, NSUInteger width, NSUInteger height, NSUInteger levels) const;

    std::uint64_t memory_budget_ = 0;
    std::uint64_t peak_bytes_ = 0;
};

// GPU time per label, sampled where encoders begin and end: this hardware cannot sample between the
// dispatches of one encoder, so whatever needs its own number needs its own encoder.
class GpuTimer {
public:
    // Starts over for a command buffer that will open at most `max_encoders` encoders.
    void begin(MetalContext& context, std::size_t max_encoders);
    id<MTLComputeCommandEncoder> encoder(id<MTLCommandBuffer> commands, int label, MTLDispatchType type);
    // Adds the finished command buffer's milliseconds to totals[label]. A device without counters can
    // only tell the time of the whole, which goes to the first label.
    void collect(id<MTLCommandBuffer> commands, double* totals) const;

private:
    id<MTLCounterSampleBuffer> samples_;
    std::vector<int> labels_;
};

inline void barrier(id<MTLComputeCommandEncoder> encoder) { [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

}  // namespace sora::hal
