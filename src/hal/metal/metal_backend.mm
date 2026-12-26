// Metal 3 wavefront backend. Kernels: wavefront.metal. ARC is enabled for this file.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

#include "hal/metal/metal_types.h"
#include "hal/render_backend.hpp"
#include "wavefront_source.h"

namespace sora::hal {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

[[noreturn]] void fail(const std::string& what, NSError* error) {
    throw std::runtime_error(what + (error ? std::string(": ") + error.localizedDescription.UTF8String : ""));
}

void wait_for(id<MTLCommandBuffer> commands) {
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusError) fail("Metal command buffer failed", commands.error);
}

enum Stage { kRaygen, kTrace, kShade, kShadow, kAccumulate, kStageCount };

struct MetalMesh {
    std::uint64_t topology_version = 0, points_version = 0;
    id<MTLBuffer> positions, normals, indices;
    id<MTLAccelerationStructure> blas;
};

struct Pipelines {
    id<MTLComputePipelineState> raygen, prepare_rays, prepare_shadows, intersect, shade, shadow, accumulate, tonemap;
};

// Everything that must not be shared between command buffers in flight.
struct WaveSlot {
    id<MTLCommandBuffer> commands;
    id<MTLBuffer> stats;
    id<MTLCounterSampleBuffer> timestamps;  // nil when the device cannot sample stage boundaries
    std::vector<Stage> encoder_stages;
};

class MetalBackend final : public RenderBackend {
public:
    MetalBackend() {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) throw std::runtime_error("no Metal device");
        if (!device_.supportsRaytracing || !device_.supportsPrimitiveMotionBlur ||
            ![device_ supportsFamily:MTLGPUFamilyMetal3])
            throw std::runtime_error("Metal 3 with ray tracing and motion support is required");
        queue_ = [device_ newCommandQueue];

        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_0;
        // IEEE semantics: results have to be comparable with the CPU backends.
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* error = nil;
        library_ = [device_ newLibraryWithSource:@(kWavefrontSource) options:options error:&error];
        if (!library_) fail("shader compilation failed", error);
        pipelines_ = {pipeline(@"raygen"), pipeline(@"prepare_rays"), pipeline(@"prepare_shadows"),
                      pipeline(@"intersect"), pipeline(@"shade"), pipeline(@"shadow"),
                      pipeline(@"accumulate"), pipeline(@"tonemap")};
        if ([device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
            for (id<MTLCounterSet> set in device_.counterSets)
                if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamp_set_ = set;
    }

    const char* name() const override { return "metal"; }

    UploadStats upload_snapshot(const scene::Snapshot& snapshot) override {
        @autoreleasepool {
            const auto start = Clock::now();
            UploadStats stats;
            if (scene::only_view_changed(state_, snapshot)) {
                state_ = snapshot.state;  // render() reads the camera and environment from here
                stats.build_ms = ms_since(start);
                return stats;
            }
            const scene::SceneState& state = *snapshot.state;
            meshes_.resize(state.meshes.size());
            for (std::size_t i = 0; i < meshes_.size(); ++i) sync_mesh(state.meshes[i], meshes_[i], stats);

            std::vector<Material> materials(state.materials.size());
            for (std::size_t i = 0; i < materials.size(); ++i)
                if (state.materials[i].value) materials[i] = *state.materials[i].value;
            const scene::DrawList list = scene::build_draw_list(state);
            light_count_ = static_cast<std::uint32_t>(list.lights.size());
            materials_ = shared_buffer(materials);
            lights_ = shared_buffer(list.lights);
            build_tlas(list);
            stats.tlas_builds = 1;
            state_ = snapshot.state;
            stats.build_ms = ms_since(start);
            return stats;
        }
    }

    void render(const RenderConfig& config, RenderOutput& out) override {
        @autoreleasepool {
            validate(config);
            if (!state_) throw std::logic_error("render() called before upload_snapshot()");
            const auto start = Clock::now();
            const FrameParams frame = make_frame_params(config, *state_, light_count_);
            const std::size_t pixels = std::size_t{config.width} * config.height;
            const auto waves = plan_waves(config);

            out = {};
            out.width = config.width;
            out.height = config.height;
            out.stats.waves = static_cast<std::uint32_t>(waves.size());
            allocate(waves.front().pixel_count * waves.front().sample_count, pixels);
            clear_film();
            prepare_slots(config.max_bounces);

            for (std::size_t w = 0; w < waves.size(); ++w) {
                WaveSlot& slot = slots_[w % slots_.size()];
                collect(slot, out.stats);
                @autoreleasepool {
                    encode_wave(slot, frame, waves[w]);
                }
            }
            for (WaveSlot& slot : slots_) collect(slot, out.stats);

            id<MTLCommandBuffer> commands = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setBytes:&frame length:sizeof frame atIndex:kBufFrame];
            [encoder setBuffer:film_ offset:0 atIndex:kBufFilm];
            [encoder setBuffer:linear_ offset:0 atIndex:kBufLinear];
            [encoder setBuffer:rgba_ offset:0 atIndex:kBufRgba];
            dispatch(encoder, pipelines_.tonemap, pixels);
            [encoder endEncoding];
            [commands commit];
            wait_for(commands);
            out.stats.stage_ms.tonemap = (commands.GPUEndTime - commands.GPUStartTime) * 1e3;

            const Vec3* linear = static_cast<const Vec3*>(linear_.contents);
            const std::uint8_t* rgba = static_cast<const std::uint8_t*>(rgba_.contents);
            out.linear.assign(linear, linear + pixels);
            out.rgba8.assign(rgba, rgba + pixels * 4);
            track_memory();
            out.stats.peak_gpu_bytes = peak_bytes_;
            out.stats.mean_luminance = mean_luminance(out.linear);
            out.stats.render_ms = ms_since(start);
        }
    }

private:
    id<MTLComputePipelineState> pipeline(NSString* function) {
        NSError* error = nil;
        id<MTLComputePipelineState> state =
            [device_ newComputePipelineStateWithFunction:[library_ newFunctionWithName:function] error:&error];
        if (!state) fail(std::string("pipeline ") + function.UTF8String, error);
        return state;
    }

    id<MTLBuffer> new_buffer(std::size_t bytes, MTLResourceOptions options) {
        id<MTLBuffer> buffer = [device_ newBufferWithLength:std::max<std::size_t>(bytes, 16) options:options];
        if (!buffer) throw std::runtime_error("Metal allocation failed");
        return buffer;
    }

    template <class T>
    id<MTLBuffer> shared_buffer(const std::vector<T>& data) {
        id<MTLBuffer> buffer = new_buffer(data.size() * sizeof(T), MTLResourceStorageModeShared);
        if (!data.empty()) std::memcpy(buffer.contents, data.data(), data.size() * sizeof(T));
        return buffer;
    }

    void track_memory() { peak_bytes_ = std::max<std::uint64_t>(peak_bytes_, device_.currentAllocatedSize); }

    id<MTLAccelerationStructure> build(MTLAccelerationStructureDescriptor* descriptor) {
        const MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:descriptor];
        id<MTLAccelerationStructure> structure =
            [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        id<MTLBuffer> scratch = new_buffer(sizes.buildScratchBufferSize, MTLResourceStorageModePrivate);
        if (!structure) throw std::runtime_error("acceleration structure allocation failed");
        track_memory();
        id<MTLCommandBuffer> commands = [queue_ commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
        [encoder buildAccelerationStructure:structure
                                 descriptor:descriptor
                              scratchBuffer:scratch
                        scratchBufferOffset:0];
        [encoder endEncoding];
        [commands commit];
        wait_for(commands);
        return structure;
    }

    void sync_mesh(const scene::Slot<scene::MeshState>& slot, MetalMesh& dst, UploadStats& stats) {
        if (!slot.value) {
            dst = {};
            return;
        }
        const scene::MeshState& src = *slot.value;
        const bool known = dst.topology_version != 0;
        const bool new_topology = dst.topology_version != src.topology_version;
        if (!new_topology && dst.points_version == src.points_version) return;

        const scene::Mesh& mesh = *src.data;
        std::uint64_t& vertex_bytes = known ? stats.vertex_reupload_bytes : stats.vertex_upload_bytes;
        dst.positions = shared_buffer(mesh.positions);
        vertex_bytes += mesh.positions.size() * sizeof(Vec3);
        dst.normals = mesh.normals.empty() ? nil : shared_buffer(mesh.normals);
        vertex_bytes += mesh.normals.size() * sizeof(Vec3);
        if (new_topology) {
            dst.indices = shared_buffer(mesh.indices);
            stats.index_bytes += mesh.indices.size() * sizeof(std::uint32_t);
        }

        MTLAccelerationStructureTriangleGeometryDescriptor* geometry =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geometry.vertexBuffer = dst.positions;
        geometry.vertexStride = sizeof(Vec3);
        geometry.vertexFormat = MTLAttributeFormatFloat3;
        geometry.indexBuffer = dst.indices;
        geometry.indexType = MTLIndexTypeUInt32;
        geometry.triangleCount = mesh.indices.size() / 3;
        geometry.opaque = YES;
        MTLPrimitiveAccelerationStructureDescriptor* descriptor =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        descriptor.geometryDescriptors = @[ geometry ];
        dst.blas = build(descriptor);
        ++stats.blas_builds;
        dst.topology_version = src.topology_version;
        dst.points_version = src.points_version;
    }

    void build_tlas(const scene::DrawList& list) {
        NSMutableArray<id<MTLAccelerationStructure>>* blases = [NSMutableArray array];
        std::vector<std::uint32_t> blas_index(meshes_.size(), 0);
        resident_.clear();
        for (std::size_t i = 0; i < meshes_.size(); ++i) {
            const MetalMesh& m = meshes_[i];
            if (!m.blas) continue;
            blas_index[i] = static_cast<std::uint32_t>(blases.count);
            [blases addObject:m.blas];
            resident_.insert(resident_.end(), {m.blas, m.positions, m.indices});
            if (m.normals) resident_.push_back(m.normals);
        }

        static_assert(sizeof(MTLPackedFloat4x3) == sizeof(Affine));
        std::vector<GpuInstance> instances;
        std::vector<MTLAccelerationStructureMotionInstanceDescriptor> descriptors;
        std::vector<Affine> keys;
        for (const scene::DrawInstance& in : list.instances) {
            const MetalMesh& m = meshes_[in.mesh];
            instances.push_back({in.transform.open, in.transform.close, m.positions.gpuAddress,
                                 m.normals ? m.normals.gpuAddress : 0, m.indices.gpuAddress, in.material,
                                 in.first_light});
            MTLAccelerationStructureMotionInstanceDescriptor d{};
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
            d.mask = 0xff;
            d.accelerationStructureIndex = blas_index[in.mesh];
            d.motionTransformsStartIndex = static_cast<std::uint32_t>(keys.size());
            d.motionTransformsCount = 2;
            d.motionStartBorderMode = d.motionEndBorderMode = MTLMotionBorderModeClamp;
            d.motionStartTime = 0.0f;
            d.motionEndTime = 1.0f;
            descriptors.push_back(d);
            keys.push_back(in.transform.open);
            keys.push_back(in.transform.close);
        }
        instances_ = shared_buffer(instances);

        MTLInstanceAccelerationStructureDescriptor* descriptor = [MTLInstanceAccelerationStructureDescriptor descriptor];
        descriptor.instancedAccelerationStructures = blases;
        descriptor.instanceCount = descriptors.size();
        descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        descriptor.instanceDescriptorBuffer = shared_buffer(descriptors);
        descriptor.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        descriptor.motionTransformBuffer = shared_buffer(keys);
        descriptor.motionTransformCount = keys.size();
        tlas_ = build(descriptor);
    }

    void allocate(std::uint32_t capacity, std::size_t pixels) {
        if (capacity > capacity_) {
            const auto gpu_only = MTLResourceStorageModePrivate;
            time_ = new_buffer(capacity * sizeof(float), gpu_only);
            throughput_ = new_buffer(capacity * sizeof(Vec3), gpu_only);
            radiance_ = new_buffer(capacity * sizeof(Vec3), gpu_only);
            bsdf_pdf_ = new_buffer(capacity * sizeof(float), gpu_only);
            for (auto& rays : rays_) rays = new_buffer(capacity * sizeof(RayItem), gpu_only);
            hits_ = new_buffer(capacity * sizeof(HitItem), gpu_only);
            shadows_ = new_buffer(capacity * sizeof(ShadowRayItem), gpu_only);
            queues_ = new_buffer(sizeof(QueueState), gpu_only);
            capacity_ = capacity;
        }
        if (pixels > film_pixels_) {
            film_ = new_buffer(pixels * sizeof(Vec3), MTLResourceStorageModePrivate);
            linear_ = new_buffer(pixels * sizeof(Vec3), MTLResourceStorageModeShared);
            rgba_ = new_buffer(pixels * 4, MTLResourceStorageModeShared);
            film_pixels_ = pixels;
        }
    }

    void clear_film() {
        id<MTLCommandBuffer> commands = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit fillBuffer:film_ range:NSMakeRange(0, film_.length) value:0];
        [blit endEncoding];
        [commands commit];
    }

    void prepare_slots(std::uint32_t max_bounces) {
        const NSUInteger samples = 2 * (2 + 3 * (max_bounces + 1));
        for (WaveSlot& slot : slots_) {
            slot.commands = nil;  // drops leftovers of a render() that threw
            if (!slot.stats) slot.stats = new_buffer(sizeof(WaveStats), MTLResourceStorageModeShared);
            if (timestamp_set_ && slot.timestamps.sampleCount < samples) {
                MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = timestamp_set_;
                d.sampleCount = samples;
                d.storageMode = MTLStorageModeShared;
                slot.timestamps = [device_ newCounterSampleBufferWithDescriptor:d error:nil];
            }
        }
    }

    // Each stage gets its own encoder so that it can be timed at encoder boundaries.
    id<MTLComputeCommandEncoder> begin_stage(WaveSlot& slot, Stage stage) {
        MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
        if (slot.timestamps) {
            const NSUInteger index = slot.encoder_stages.size() * 2;
            pass.sampleBufferAttachments[0].sampleBuffer = slot.timestamps;
            pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = index;
            pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = index + 1;
        }
        slot.encoder_stages.push_back(stage);
        return [slot.commands computeCommandEncoderWithDescriptor:pass];
    }

    static void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, NSUInteger threads) {
        [encoder setComputePipelineState:state];
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
    }

    void dispatch_queue(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, NSUInteger offset) {
        [encoder setComputePipelineState:state];
        [encoder dispatchThreadgroupsWithIndirectBuffer:queues_
                                   indirectBufferOffset:offset
                                  threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
    }

    void bind_scene(id<MTLComputeCommandEncoder> encoder) {
        [encoder setAccelerationStructure:tlas_ atBufferIndex:kBufTlas];
        if (!resident_.empty())
            [encoder useResources:resident_.data() count:resident_.size() usage:MTLResourceUsageRead];
    }

    void encode_wave(WaveSlot& slot, const FrameParams& frame, const WaveParams& wave) {
        std::memset(slot.stats.contents, 0, sizeof(WaveStats));
        slot.encoder_stages.clear();
        slot.commands = [queue_ commandBuffer];

        id<MTLComputeCommandEncoder> e = begin_stage(slot, kRaygen);
        [e setBytes:&frame length:sizeof frame atIndex:kBufFrame];
        [e setBytes:&wave length:sizeof wave atIndex:kBufWave];
        [e setBuffer:time_ offset:0 atIndex:kBufTime];
        [e setBuffer:throughput_ offset:0 atIndex:kBufThroughput];
        [e setBuffer:radiance_ offset:0 atIndex:kBufRadiance];
        [e setBuffer:bsdf_pdf_ offset:0 atIndex:kBufBsdfPdf];
        [e setBuffer:rays_[0] offset:0 atIndex:kBufRaysOut];
        [e setBuffer:queues_ offset:0 atIndex:kBufQueues];
        dispatch(e, pipelines_.raygen, NSUInteger{wave.pixel_count} * wave.sample_count);
        [e endEncoding];

        for (std::uint32_t depth = 0; depth <= frame.max_bounces; ++depth) {
            const StageParams stage{depth, depth & 1u};

            e = begin_stage(slot, kTrace);
            [e setBytes:&stage length:sizeof stage atIndex:kBufStage];
            [e setBuffer:queues_ offset:0 atIndex:kBufQueues];
            [e setBuffer:slot.stats offset:0 atIndex:kBufStats];
            dispatch(e, pipelines_.prepare_rays, 1);
            [e setBuffer:time_ offset:0 atIndex:kBufTime];
            [e setBuffer:rays_[stage.in_queue] offset:0 atIndex:kBufRaysIn];
            [e setBuffer:hits_ offset:0 atIndex:kBufHits];
            bind_scene(e);
            dispatch_queue(e, pipelines_.intersect, offsetof(QueueState, ray_groups));
            [e endEncoding];

            e = begin_stage(slot, kShade);
            [e setBytes:&frame length:sizeof frame atIndex:kBufFrame];
            [e setBytes:&wave length:sizeof wave atIndex:kBufWave];
            [e setBytes:&stage length:sizeof stage atIndex:kBufStage];
            [e setBuffer:time_ offset:0 atIndex:kBufTime];
            [e setBuffer:throughput_ offset:0 atIndex:kBufThroughput];
            [e setBuffer:radiance_ offset:0 atIndex:kBufRadiance];
            [e setBuffer:bsdf_pdf_ offset:0 atIndex:kBufBsdfPdf];
            [e setBuffer:rays_[stage.in_queue] offset:0 atIndex:kBufRaysIn];
            [e setBuffer:rays_[stage.in_queue ^ 1u] offset:0 atIndex:kBufRaysOut];
            [e setBuffer:hits_ offset:0 atIndex:kBufHits];
            [e setBuffer:shadows_ offset:0 atIndex:kBufShadows];
            [e setBuffer:queues_ offset:0 atIndex:kBufQueues];
            [e setBuffer:instances_ offset:0 atIndex:kBufInstances];
            [e setBuffer:materials_ offset:0 atIndex:kBufMaterials];
            [e setBuffer:lights_ offset:0 atIndex:kBufLights];
            bind_scene(e);
            dispatch_queue(e, pipelines_.shade, offsetof(QueueState, ray_groups));
            [e endEncoding];

            e = begin_stage(slot, kShadow);
            [e setBuffer:queues_ offset:0 atIndex:kBufQueues];
            [e setBuffer:slot.stats offset:0 atIndex:kBufStats];
            dispatch(e, pipelines_.prepare_shadows, 1);
            [e setBuffer:time_ offset:0 atIndex:kBufTime];
            [e setBuffer:radiance_ offset:0 atIndex:kBufRadiance];
            [e setBuffer:shadows_ offset:0 atIndex:kBufShadows];
            bind_scene(e);
            dispatch_queue(e, pipelines_.shadow, offsetof(QueueState, shadow_groups));
            [e endEncoding];
        }

        e = begin_stage(slot, kAccumulate);
        [e setBytes:&wave length:sizeof wave atIndex:kBufWave];
        [e setBuffer:radiance_ offset:0 atIndex:kBufRadiance];
        [e setBuffer:film_ offset:0 atIndex:kBufFilm];
        [e setBuffer:slot.stats offset:0 atIndex:kBufStats];
        dispatch(e, pipelines_.accumulate, wave.pixel_count);
        [e endEncoding];
        [slot.commands commit];
    }

    // Waits for the slot's command buffer, if any, and adds its counters to the frame totals.
    void collect(WaveSlot& slot, RenderStats& stats) {
        if (!slot.commands) return;
        id<MTLCommandBuffer> commands = slot.commands;
        slot.commands = nil;
        wait_for(commands);
        const WaveStats& w = *static_cast<const WaveStats*>(slot.stats.contents);
        stats.path_rays += w.path_rays;
        stats.shadow_rays += w.shadow_rays;
        stats.nan_count += w.nan_count;
        stats.inf_count += w.inf_count;
        stats.time_mismatch_count += w.time_mismatch_count;
        track_memory();
        if (!slot.timestamps) return;

        const std::size_t encoders = slot.encoder_stages.size();
        NSData* data = [slot.timestamps resolveCounterRange:NSMakeRange(0, encoders * 2)];
        const auto* ticks = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
        if (!ticks || data.length < encoders * 2 * sizeof(MTLCounterResultTimestamp)) return;
        // GPU ticks have no documented unit; calibrate them against the command buffer's own duration.
        const double span = static_cast<double>(ticks[encoders * 2 - 1].timestamp - ticks[0].timestamp);
        if (span <= 0.0) return;
        const double ms_per_tick = (commands.GPUEndTime - commands.GPUStartTime) * 1e3 / span;
        double totals[kStageCount] = {};
        for (std::size_t i = 0; i < encoders; ++i)
            if (ticks[i * 2 + 1].timestamp > ticks[i * 2].timestamp)
                totals[slot.encoder_stages[i]] +=
                    static_cast<double>(ticks[i * 2 + 1].timestamp - ticks[i * 2].timestamp) * ms_per_tick;
        stats.stage_ms.raygen += totals[kRaygen];
        stats.stage_ms.trace += totals[kTrace];
        stats.stage_ms.shade += totals[kShade];
        stats.stage_ms.shadow += totals[kShadow];
        stats.stage_ms.accumulate += totals[kAccumulate];
    }

    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLLibrary> library_;
    id<MTLCounterSet> timestamp_set_;
    Pipelines pipelines_;

    std::shared_ptr<const scene::SceneState> state_;
    std::vector<MetalMesh> meshes_;
    std::vector<id<MTLResource>> resident_;
    id<MTLAccelerationStructure> tlas_;
    id<MTLBuffer> instances_, materials_, lights_;
    std::uint32_t light_count_ = 0;

    std::uint32_t capacity_ = 0;
    std::size_t film_pixels_ = 0;
    id<MTLBuffer> time_, throughput_, radiance_, bsdf_pdf_, rays_[2], hits_, shadows_, queues_;
    id<MTLBuffer> film_, linear_, rgba_;
    std::vector<WaveSlot> slots_ = std::vector<WaveSlot>(3);
    std::uint64_t peak_bytes_ = 0;
};

}  // namespace

std::unique_ptr<RenderBackend> make_metal_backend() {
    @autoreleasepool {
        return std::make_unique<MetalBackend>();
    }
}

}  // namespace sora::hal
