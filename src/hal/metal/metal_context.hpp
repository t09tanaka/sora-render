// Device, queue, shader compilation, buffers and GPU timing: the Metal plumbing both integrators
// share. Objective-C++ with ARC.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstring>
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

class MetalContext {
public:
    MetalContext();

    enum class Math {
        kStrict,   // IEEE semantics, comparable bit for bit with the CPU backend up to libm
        kRelaxed,  // may reassociate and fuse, but still honours NaN and infinity
    };
    id<MTLLibrary> compile(const char* source, Math math, NSDictionary<NSString*, NSObject*>* macros = nil);
    id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString* function);

    id<MTLBuffer> buffer(std::size_t bytes, MTLResourceOptions options);
    template <class T>
    id<MTLBuffer> shared_buffer(const std::vector<T>& data) {
        id<MTLBuffer> result = buffer(data.size() * sizeof(T), MTLResourceStorageModeShared);
        if (!data.empty()) std::memcpy(result.contents, data.data(), data.size() * sizeof(T));
        return result;
    }

    void track_memory();
    std::uint64_t peak_bytes() const { return peak_bytes_; }

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCounterSet> timestamps;  // nil when the device cannot sample stage boundaries

private:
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
