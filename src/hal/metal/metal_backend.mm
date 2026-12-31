// Metal 3 backend: the reference wavefront path tracer (kernels: wavefront.metal) and the entry point
// of the fast mode (metal_fast.mm). ARC is enabled for this file.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

#include "core/light_tree.hpp"
#include "core/manifold.hpp"
#include "hal/metal/manifold_types.h"
#include "hal/metal/metal_context.hpp"
#include "hal/metal/metal_fast.hpp"
#include "hal/metal/metal_present.hpp"
#include "hal/metal/metal_scene.hpp"
#include "hal/render_backend.hpp"
#include "wavefront_shader.h"

namespace sora::hal {

namespace {

enum Stage { kRaygen, kTrace, kMedium, kFogShadow, kShade, kShadow, kAccumulate, kPresent, kStageCount };

struct Pipelines {
    id<MTLComputePipelineState> raygen, prepare, intersect, medium, shade, shadow, accumulate;
    id<MTLComputePipelineState> prepare_fog, fog_sunlight;    // nil without fog, and the second one without a sun
    id<MTLComputePipelineState> prepare_panes, shadow_panes;  // nil without panes
    id<MTLComputePipelineState> prepare_mirrors, trace_mirrors;  // nil without kFeatureMirrors
    id<MTLComputePipelineState> prepare_moving, intersect_moving, shadow_moving;  // nil without kFeatureStillApart
    id<MTLComputePipelineState> accumulate_aov;  // nil unless the images of SurfaceAov are wanted
    id<MTLComputePipelineState> measure_pilot, resolve_adaptive;  // nil without adaptive sampling
    id<MTLComputePipelineState> see;  // nil without temporal reuse
};

// Waves in one command buffer: enough to keep the GPU busy, few enough to let other programs draw in
// between. The 32-bit ray counters of a command buffer hold 60 such waves at the deepest setting.
constexpr std::size_t kWavesPerBatch = 8;

// Everything that must not be shared between command buffers in flight.
struct Batch {
    id<MTLCommandBuffer> commands;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLBuffer> stats;
    GpuTimer timer;
};

class MetalBackend final : public RenderBackend {
public:
    const char* name() const override { return "metal"; }

    UploadStats upload_snapshot(const scene::Snapshot& snapshot) override {
        @autoreleasepool {
            const bool same = scene::only_view_changed(scene_.state(), snapshot);
            const UploadStats stats = scene_.upload(snapshot);
            if (!same) forget_mirrors();
            if (!same) light_tree_ = light_trails_ = nil;
            return stats;
        }
    }

    void begin_interval(std::uint32_t poses) override { scene_.begin_interval(poses); }

    void prepare(const RenderConfig& config) override {
        @autoreleasepool {
            presenter_.prepare();
            std::uint32_t features = scene_.state() ? scene::features(*scene_.state()) : 0;
            if (config.manifold_nee && scene_.state()) {
                sync_mirrors();
                if (mirrors_.lights.node_count > 0) features |= kFeatureMirrors;
            }
            if (uses_light_tree(config) && scene_.state() && scene::wants_light_tree(scene_.light_count())) {
                sync_light_tree();
                features |= kFeatureLightTree;
            }
            if (config.mode == RenderMode::kPathTrace && scene_.apart()) {
                scene_.sync_apart();
                features |= kFeatureStillApart;
            }
            if (config.mode == RenderMode::kFast) fast_.prepare(scene_.moving(), features & kFastFeatures);
            else pipelines_ = compile(scene_.moving(), features, config.aov, config.sampler == kSamplerBlueNoise, config.verify,
                                      samples_adaptively(config), config.temporal);
        }
    }

    std::optional<MemoryEstimate> estimate_memory(const RenderConfig& asked, const scene::SceneState& state,
                                                  const MemoryDemand& demand) override {
        @autoreleasepool {
            RenderConfig config = asked;
            config.aov = asked.aov || asked.temporal;  // see render_in_steps()
            validate(config);
            MemoryEstimate sum;
            sum.budget = context_.memory_budget();
            scene_.estimate(state, demand, sum);
            sum.framebuffers = Presenter::estimate(config, demand.images);
            std::uint32_t features = scene::features(state);
            if (config.manifold_nee) {
                const scene::DrawList list = scene::build_draw_list(state);
                const scene::MirrorCounts counts = scene::count_mirrors(state, list, scene::build_sky_lights(state, list, {}));
                if (counts.triangles > 0) features |= kFeatureMirrors;
                sum.geometry += mirror_bytes(counts.nodes, counts.triangles, list.instances.size());
            }
            if (config.mode == RenderMode::kFast) {
                sum.fast_state = FastRenderer::estimate(config, features & kFastFeatures, state.instances.size());
                return sum;
            }
            sum.acceleration_structures += scene_.apart_bytes(state);
            if (uses_light_tree(config)) {
                const std::size_t lights = scene::build_draw_list(state).lights.size();
                if (scene::wants_light_tree(lights)) {
                    features |= kFeatureLightTree;
                    sum.geometry += MetalContext::buffer_size(scene::light_tree_nodes(lights) * sizeof(LightNode)) +
                                    MetalContext::buffer_size(lights * sizeof(std::uint32_t));
                }
            }
            const WaveParams wave = plan_waves(config).front();
            sum.framebuffers += MetalContext::buffer_size(std::uint64_t{config.width} * config.height * sizeof(Vec3));
            sum.path_state = path_bytes(wave.pixel_count * wave.sample_count, features, config.aov);
            sum.framebuffers += MetalContext::buffer_size(aov_entries(std::uint64_t{config.width} * config.height, config.aov) *
                                                          sizeof(SurfaceAov));
            const std::uint64_t pixels = std::uint64_t{config.width} * config.height;
            if (config.temporal)  // what the host keeps is in the same memory
                sum.framebuffers += MetalContext::buffer_size(pixels * sizeof(HitItem)) + TemporalHistory::bytes(pixels);
            if (samples_adaptively(config)) sum.framebuffers += adaptive_bytes(std::uint64_t{config.width} * config.height);
            return sum;
        }
    }

    void render(const RenderConfig& config, RenderOutput& out) override {
        @autoreleasepool {
            validate(config);
            if (!scene_.state()) throw std::logic_error("render() called before upload_snapshot()");
            const auto start = Clock::now();
            prepare(config);
            out = {};  // its images may be the memory for the new ones
            if (config.mode == RenderMode::kFast) fast_.render(config, scene_, presenter_, out.stats);
            else trace_paths(config, out.stats);
            if (!config.hidden) {
                presenter_.read(config, out);
                if (config.aov) read_aov(config, out);
                count_invalid_pixels(out);
            }
            scene_.expect_rays(out.stats.path_rays + out.stats.shadow_rays);
            context_.track_memory();
            out.stats.peak_gpu_bytes = context_.peak_bytes();
            out.stats.render_ms = ms_since(start);
        }
    }

    std::span<const HitItem> seen_surfaces(const RenderConfig& config, float shutter_t) override {
        @autoreleasepool {
            validate(config);
            if (!scene_.state()) throw std::logic_error("seen_surfaces() called before upload_snapshot()");
            RenderConfig wanted = config;
            wanted.temporal = true;
            prepare(wanted);
            const std::size_t pixels = std::size_t{config.width} * config.height;
            if (!seen_ || seen_.length < pixels * sizeof(HitItem))
                seen_ = context_.buffer(pixels * sizeof(HitItem), MTLResourceStorageModeShared);
            frame_ = make_frame_params(config, *scene_.state(), scene_.light_count());
            camera_motion_ = scene::camera_motion(scene_.state()->camera);
            set_stage(0);
            id<MTLCommandBuffer> commands = [context_.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [commands computeCommandEncoder];
            [e setBytes:&frame_ length:sizeof frame_ atIndex:kBufFrame];
            [e setBytes:&stage_ length:sizeof stage_ atIndex:kBufStage];
            [e setBytes:&camera_motion_ length:sizeof camera_motion_ atIndex:kBufCameraMotion];
            [e setBytes:&shutter_t length:sizeof shutter_t atIndex:kBufTime];
            [e setBuffer:seen_ offset:0 atIndex:kBufHits];
            [e setBuffer:scene_.instances offset:0 atIndex:kBufInstances];
            [e setBuffer:scene_.materials offset:0 atIndex:kBufMaterials];
            [e setBuffer:scene_.lights offset:0 atIndex:kBufLights];
            [e setBuffer:scene_.textures offset:0 atIndex:kBufTextures];
            scene_.bind_tlas(e, kBufTlas, (features_ & kFeatureStillApart) != 0);
            dispatch(e, pipelines_.see, pixels);
            [e endEncoding];
            [commands commit];
            wait_for(commands);
            return {contents<HitItem>(seen_), pixels};
        }
    }

private:
    // What the kernels count are samples. Whatever else goes wrong shows in the mean of the image, which is known
    // already, so a sound image costs nothing.
    static void count_invalid_pixels(RenderOutput& out) {
        if (std::isfinite(out.stats.mean_luminance)) return;
        for (Vec3 c : out.linear) {
            if (std::isnan(c.x) || std::isnan(c.y) || std::isnan(c.z)) ++out.stats.nan_count;
            else if (std::isinf(c.x) || std::isinf(c.y) || std::isinf(c.z)) ++out.stats.inf_count;
        }
    }

    // Copies the sums of the last command buffer, which has completed, as means.
    void read_aov(const RenderConfig& config, RenderOutput& out) const {
        const SurfaceAov* film = static_cast<const SurfaceAov*>(aov_film_.contents);
        const std::size_t pixels = std::size_t{config.width} * config.height;
        out.albedo.resize(pixels);
        out.normal.resize(pixels);
        const std::uint32_t* counts = samples_adaptively(config) ? contents<std::uint32_t>(sample_counts_) : nullptr;
        for (std::size_t i = 0; i < pixels; ++i) {
            const float samples = static_cast<float>(counts ? counts[i] : config.spp);
            out.albedo[i] = film[i].albedo / samples;
            out.normal[i] = film[i].normal / samples;
        }
    }

    // Kernels contain only what the scene needs, so that nobody pays for what others use.
    const Pipelines& compile(bool moving, std::uint32_t features, bool aov, bool blue_noise, bool verify, bool adaptive,
                             bool temporal) {
        features_ = features;
        aov_wanted_ = aov;
        Pipelines& p = compiled_[{moving, features, aov, blue_noise, verify, adaptive, temporal}];
        if (p.accumulate) return p;
        if (!libraries_[moving])
            libraries_[moving] = context_.compile(kWavefrontShader, MetalContext::Math::kStrict, moving);
        id<MTLLibrary> library = libraries_[moving];
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&features type:MTLDataTypeUInt atIndex:kConstantFeatures];
        [constants setConstantValue:&aov type:MTLDataTypeBool atIndex:kConstantAov];
        [constants setConstantValue:&blue_noise type:MTLDataTypeBool atIndex:kConstantBlueNoise];
        [constants setConstantValue:&verify type:MTLDataTypeBool atIndex:kConstantVerify];
        [constants setConstantValue:&adaptive type:MTLDataTypeBool atIndex:kConstantAdaptive];
        const auto make = [&](NSString* name) { return context_.pipeline(library, name, constants); };
        const auto make_if = [&](bool wanted, NSString* name) { return wanted ? make(name) : nil; };
        const bool mirrors = (features & kFeatureMirrors) != 0, panes = (features & kFeaturePanes) != 0,
                   fog = (features & kFeatureFog) != 0, sun = (features & kFeatureSun) != 0,
                   apart = (features & kFeatureStillApart) != 0;
        p = {make(@"raygen"), make(@"prepare"), make(@"intersect"), make_if(fog, @"medium"),
             make(@"shade"),  make(@"shadow"),  make(@"accumulate"),
             make_if(fog, @"prepare_fog"), make_if(fog && sun, @"fog_sunlight"),
             make_if(panes, @"prepare_panes"), make_if(panes, @"shadow_panes"),
             make_if(mirrors, @"prepare_mirrors"), make_if(mirrors, @"trace_mirrors"),
             make_if(apart, @"prepare_moving"), make_if(apart, @"intersect_moving"), make_if(apart, @"shadow_moving"),
             make_if(aov, @"accumulate_aov"),
             make_if(adaptive, @"measure_pilot"), make_if(adaptive, @"resolve_adaptive"),
             make_if(temporal, @"see")};
        return p;
    }

    // Entries of what kernels only touch for some scenes. Its slot must not be empty, even so.
    static std::size_t media(std::size_t capacity, std::uint32_t features) {
        return (features & (kFeatureGlass | kFeatureFog)) ? capacity : 1;
    }
    static std::size_t straight(std::size_t capacity, std::uint32_t features) {
        return (features & kFeaturePanes) ? capacity : 1;
    }
    static std::size_t cones(std::size_t capacity, std::uint32_t features) {
        return (features & kFeatureTextures) ? capacity : 1;
    }

    static std::size_t mirror_paths(std::size_t capacity, std::uint32_t features) {
        return (features & kFeatureMirrors) ? capacity : 0;
    }

    static std::size_t light_vertices(std::size_t capacity, std::uint32_t features) {
        return (features & kFeatureLightTree) ? capacity : 0;
    }

    static std::uint64_t mirror_bytes(std::uint64_t nodes, std::uint64_t triangles, std::uint64_t instances) {
        if (triangles == 0) return 0;
        return MetalContext::buffer_size(nodes * sizeof(MirrorNode)) +
               MetalContext::buffer_size(triangles * sizeof(MirrorTriangle)) +
               MetalContext::buffer_size(instances * sizeof(MirrorInstance));
    }
    void forget_mirrors() {
        mirrors_ = {};
        mirror_nodes_ = mirror_triangles_ = mirror_instances_ = nil;
        mirrors_built_ = false;
    }
    // Brings what the scene has of them to the GPU, once for every scene.
    void sync_mirrors() {
        if (mirrors_built_) return;
        const scene::SceneState& state = *scene_.state();
        const scene::DrawList list = scene::build_draw_list(state);
        const scene::MirrorCounts counts = scene::count_mirrors(state, list, scene_.sky);
        context_.check_budget(mirror_bytes(counts.nodes, counts.triangles, list.instances.size()), "Metal mirrors");
        const scene::MirrorScene built = scene::build_mirrors(state, list, scene_.sky);
        if (built.lights.node_count > 0) {
            mirror_nodes_ = context_.shared_buffer(built.nodes);
            mirror_triangles_ = context_.shared_buffer(built.triangles);
            mirror_instances_ = context_.shared_buffer(built.instances);
        }
        mirrors_.lights = built.lights;
        mirrors_built_ = true;
    }

    static bool uses_light_tree(const RenderConfig& config) { return config.light_tree && config.mode == RenderMode::kPathTrace; }
    // Likewise.
    void sync_light_tree() {
        if (light_tree_) return;
        const scene::SceneState& state = *scene_.state();
        const scene::DrawList list = scene::build_draw_list(state);
        const scene::LightTree tree = scene::build_light_tree(scene::light_bounds(state, list));
        light_trails_ = context_.shared_buffer(tree.trails);
        light_tree_ = context_.shared_buffer(tree.nodes);  // last, as it tells that both are there
    }

    template <class T>
    static T* contents(id<MTLBuffer> buffer) { return static_cast<T*>(buffer.contents); }

    // Of adaptive sampling, by pixel: what the pilot tells, the samples in the end, and the list of those that get more.
    static std::uint64_t adaptive_bytes(std::uint64_t pixels) {
        return MetalContext::buffer_size(pixels * sizeof(float)) + 2 * MetalContext::buffer_size(pixels * sizeof(std::uint32_t));
    }
    void allocate_adaptive(std::size_t pixels) {
        const auto grow = [&](id<MTLBuffer> __strong& buffer, std::size_t bytes) {  // the host reads and writes them
            if (!buffer || buffer.length < bytes) buffer = context_.buffer(bytes, MTLResourceStorageModeShared);
        };
        grow(pilot_, pixels * sizeof(float));
        grow(sample_counts_, pixels * sizeof(std::uint32_t));
        grow(listed_pixels_, pixels * sizeof(std::uint32_t));
    }

    static std::size_t aov_entries(std::size_t count, bool aov) { return aov ? count : 1; }

    // All that allocate() makes but the films. Keep the two alike.
    static std::uint64_t path_bytes(std::uint64_t capacity, std::uint32_t features, bool aov) {
        std::uint64_t sum = 0;
        for (const std::uint64_t bytes : {sizeof(float), sizeof(Vec3), sizeof(Vec3), sizeof(float), sizeof(RayItem),
                                          sizeof(RayItem), sizeof(HitItem), sizeof(ShadowRayItem)})
            sum += MetalContext::buffer_size(capacity * bytes);
        if (const std::uint64_t paths = mirror_paths(capacity, features))
            sum += MetalContext::buffer_size(paths * sizeof(MirrorPath)) + MetalContext::buffer_size(paths * sizeof(MirrorJob));
        if (const std::uint64_t paths = light_vertices(capacity, features)) sum += MetalContext::buffer_size(paths * sizeof(LightVertex));
        return sum + MetalContext::buffer_size(sizeof(QueueState)) +
               MetalContext::buffer_size(media(capacity, features) * sizeof(std::uint32_t)) +
               MetalContext::buffer_size(straight(capacity, features) * sizeof(float)) +
               MetalContext::buffer_size(cones(capacity, features) * sizeof(RayCone)) +
               MetalContext::buffer_size(aov_entries(capacity, aov) * sizeof(SurfaceAov));
    }

    void allocate(std::uint32_t capacity, std::uint32_t pixels) {
        const auto gpu_only = MTLResourceStorageModePrivate;
        if (capacity > capacity_) {
            time_ = context_.buffer(capacity * sizeof(float), gpu_only);
            throughput_ = context_.buffer(capacity * sizeof(Vec3), gpu_only);
            radiance_ = context_.buffer(capacity * sizeof(Vec3), gpu_only);
            bsdf_pdf_ = context_.buffer(capacity * sizeof(float), gpu_only);
            medium_ = nil;
            for (auto& rays : rays_) rays = context_.buffer(capacity * sizeof(RayItem), gpu_only);
            hits_ = context_.buffer(capacity * sizeof(HitItem), gpu_only);
            shadows_ = context_.buffer(capacity * sizeof(ShadowRayItem), gpu_only);
            queues_ = context_.buffer(sizeof(QueueState), gpu_only);
            capacity_ = capacity;
        }
        const auto grow = [&](id<MTLBuffer> __strong& buffer, std::size_t bytes) {
            if (!buffer || buffer.length < bytes) buffer = context_.buffer(bytes, gpu_only);
        };
        grow(medium_, media(capacity_, features_) * sizeof(std::uint32_t));
        grow(straight_, straight(capacity_, features_) * sizeof(float));
        grow(cones_, cones(capacity_, features_) * sizeof(RayCone));
        grow(aov_, aov_entries(capacity_, aov_wanted_) * sizeof(SurfaceAov));
        if (const std::size_t paths = light_vertices(capacity_, features_)) grow(light_vertices_, paths * sizeof(LightVertex));
        if (const std::size_t paths = mirror_paths(capacity_, features_)) {
            grow(mirror_paths_, paths * sizeof(MirrorPath));
            grow(mirror_jobs_, paths * sizeof(MirrorJob));
            mirrors_.nodes = mirror_nodes_.gpuAddress;
            mirrors_.triangles = mirror_triangles_.gpuAddress;
            mirrors_.instances = mirror_instances_.gpuAddress;
            mirrors_.paths = mirror_paths_.gpuAddress;
            mirrors_.jobs = mirror_jobs_.gpuAddress;
        }
        const std::size_t aov_bytes = aov_entries(pixels, aov_wanted_) * sizeof(SurfaceAov);
        if (!aov_film_ || aov_film_.length < aov_bytes)
            aov_film_ = context_.buffer(aov_bytes, MTLResourceStorageModeShared);  // the host reads it
        if (pixels > film_pixels_) {
            film_ = context_.buffer(pixels * sizeof(Vec3), gpu_only);
            film_pixels_ = pixels;
        }
        presenter_.allocate(pixels);
    }

    void trace_paths(const RenderConfig& config, RenderStats& stats) {
        const auto waves = plan_waves(config);
        const bool adaptive = samples_adaptively(config);
        const std::uint32_t pixels = config.width * config.height, capacity = waves.front().pixel_count * waves.front().sample_count;
        frame_ = make_frame_params(config, *scene_.state(), scene_.light_count());
        camera_motion_ = scene::camera_motion(scene_.state()->camera);
        profile_ = config.profile;
        if (profile_) stats.stage_ms.emplace();
        allocate(capacity, pixels);
        if (adaptive) allocate_adaptive(pixels);
        for (Batch& batch : batches_) batch.commands = nil;  // drops leftovers of a render() that threw
        extra_ = false;
        if (!adaptive) return run(waves, true, config, stats);
        run(plan_pilot(config), false, config, stats);
        const auto more = plan_extra_samples(config, {contents<float>(pilot_), pixels},
                                             {contents<std::uint32_t>(sample_counts_), pixels},
                                             {contents<std::uint32_t>(listed_pixels_), pixels}, capacity);
        extra_ = true;
        run(more, true, config, stats);
    }

    // Traces all waves and waits for them. The `last` ones of an image, which may be none, develop it.
    void run(const std::vector<WaveParams>& waves, bool last, const RenderConfig& config, RenderStats& stats) {
        stats.waves += static_cast<std::uint32_t>(waves.size());
        stats.samples += path_count(waves);
        // Searches for mirrors take many times as long, and the system stops command buffers that keep others waiting.
        const std::size_t per_batch = profile_ || (features_ & kFeatureMirrors) ? 1 : kWavesPerBatch;
        const std::size_t encoders = profile_ ? 4 + 6 * (std::size_t{config.max_bounces} + 1) : 2;
        for (std::size_t first = 0; first == 0 || first < waves.size(); first += per_batch) {
            Batch& batch = batches_[first / per_batch % std::size(batches_)];
            finish(batch, stats);
            @autoreleasepool {
                if (!batch.stats) batch.stats = context_.buffer(sizeof(WaveStats), MTLResourceStorageModeShared);
                std::memset(batch.stats.contents, 0, sizeof(WaveStats));
                batch.timer.begin(context_, encoders);
                batch.commands = [context_.queue commandBuffer];
                const std::size_t end = std::min(first + per_batch, waves.size());
                for (std::size_t w = first; w < end; ++w) encode_wave(batch, waves[w]);
                if (last && end == waves.size()) develop_film(batch, config);
                [batch.encoder endEncoding];
                batch.encoder = nil;
                [batch.commands commit];
            }
        }
        for (Batch& batch : batches_) finish(batch, stats);
    }

    void develop_film(Batch& batch, const RenderConfig& config) {
        if (pipelines_.resolve_adaptive) {
            id<MTLComputeCommandEncoder> e = next_stage(batch, kAccumulate);
            [e setBuffer:sample_counts_ offset:0 atIndex:kBufSampleCounts];
            dispatch(e, pipelines_.resolve_adaptive, NSUInteger{config.width} * config.height);
        }
        presenter_.encode(next_stage(batch, kPresent), config, film_, pipelines_.resolve_adaptive ? 1u : config.spp,
                          frame_.camera);
    }

    void set_wave(id<MTLComputeCommandEncoder> e, const WaveParams& wave) {
        wave_ = {wave.first_pixel, wave.pixel_count, wave.first_sample, wave.sample_count,
                 extra_ ? listed_pixels_.gpuAddress : 0};
        [e setBytes:&wave_ length:sizeof wave_ atIndex:kBufWave];
    }
    // Leaves the wave as it is.
    void set_wave(id<MTLComputeCommandEncoder> e) {
        [e setBytes:&wave_ length:sizeof wave_ atIndex:kBufWave];
    }
    void set_stage(std::uint32_t depth) {
        stage_ = {depth, depth & 1u, 0, scene_.panes().low, scene_.panes().high,
                  light_tree_.gpuAddress, light_trails_.gpuAddress, light_vertices_.gpuAddress,
                  scene_.still_tlas().gpuResourceID._impl, scene_.moving_box().low, scene_.moving_box().high};
    }
    void set_depth(id<MTLComputeCommandEncoder> e, std::uint32_t depth) {
        set_stage(depth);
        [e setBytes:&stage_ length:sizeof stage_ atIndex:kBufStage];
        [e setBuffer:rays_[stage_.in_queue] offset:0 atIndex:kBufRaysIn];
        [e setBuffer:rays_[stage_.in_queue ^ 1u] offset:0 atIndex:kBufRaysOut];
    }

    // Moves on to a stage that reads what the ones before it wrote, or that may `overlap` with the last
    // one. A whole command buffer shares one encoder, since a barrier is much cheaper than a new encoder.
    // Profiling opens one per stage: the hardware takes time stamps only where encoders begin and end.
    id<MTLComputeCommandEncoder> next_stage(Batch& batch, Stage stage, bool overlap = false) {
        if (batch.encoder && !profile_ && stage != kPresent) {
            if (!overlap) barrier(batch.encoder);
            return batch.encoder;
        }
        [batch.encoder endEncoding];
        id<MTLComputeCommandEncoder> e = batch.timer.encoder(batch.commands, stage, MTLDispatchTypeConcurrent);
        batch.encoder = e;
        if (stage == kPresent) return e;
        [e setBytes:&frame_ length:sizeof frame_ atIndex:kBufFrame];
        [e setBuffer:time_ offset:0 atIndex:kBufTime];
        [e setBuffer:throughput_ offset:0 atIndex:kBufThroughput];
        [e setBuffer:radiance_ offset:0 atIndex:kBufRadiance];
        [e setBuffer:bsdf_pdf_ offset:0 atIndex:kBufBsdfPdf];
        [e setBuffer:hits_ offset:0 atIndex:kBufHits];
        [e setBuffer:shadows_ offset:0 atIndex:kBufShadows];
        [e setBuffer:queues_ offset:0 atIndex:kBufQueues];
        [e setBuffer:batch.stats offset:0 atIndex:kBufStats];
        [e setBuffer:scene_.instances offset:0 atIndex:kBufInstances];
        [e setBuffer:scene_.materials offset:0 atIndex:kBufMaterials];
        [e setBuffer:scene_.lights offset:0 atIndex:kBufLights];
        [e setBuffer:film_ offset:0 atIndex:kBufFilm];
        [e setBuffer:scene_.textures offset:0 atIndex:kBufTextures];
        [e setBytes:&scene_.state()->fog length:sizeof(Fog) atIndex:kBufFog];
        [e setBuffer:medium_ offset:0 atIndex:kBufMedium];
        [e setBuffer:straight_ offset:0 atIndex:kBufStraight];
        [e setBuffer:cones_ offset:0 atIndex:kBufCones];
        [e setBuffer:scene_.profiles offset:0 atIndex:kBufProfiles];
        [e setBuffer:scene_.light_triangles offset:0 atIndex:kBufLightTriangles];
        [e setBytes:&camera_motion_ length:sizeof camera_motion_ atIndex:kBufCameraMotion];
        [e setBytes:&scene_.sky length:sizeof(SkyLights) atIndex:kBufSky];
        [e setBuffer:scene_.sky_table offset:0 atIndex:kBufSkyTable];
        [e setBuffer:aov_ offset:0 atIndex:kBufAov];
        [e setBuffer:aov_film_ offset:0 atIndex:kBufAovFilm];
        if (features_ & kFeatureMirrors) {
            [e setBytes:&mirrors_ length:sizeof mirrors_ atIndex:kBufMirrors];
            const id<MTLResource> read[] = {mirror_nodes_, mirror_triangles_, mirror_instances_};
            const id<MTLResource> written[] = {mirror_paths_, mirror_jobs_};
            [e useResources:read count:std::size(read) usage:MTLResourceUsageRead];
            [e useResources:written count:std::size(written) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        if (features_ & kFeatureLightTree) {
            const id<MTLResource> read[] = {light_tree_, light_trails_};
            [e useResources:read count:std::size(read) usage:MTLResourceUsageRead];
            [e useResource:light_vertices_ usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        if (extra_) [e useResource:listed_pixels_ usage:MTLResourceUsageRead];
        // Two counters each for the up to three queues that shade() fills; medium() has one, and a task for every thread.
        [e setThreadgroupMemoryLength:16 atIndex:0];
        [e setThreadgroupMemoryLength:kMediumGroupSize * sizeof(FogTask) atIndex:1];
        scene_.bind_tlas(e, kBufTlas, (features_ & kFeatureStillApart) != 0);
        set_wave(e);
        set_depth(e, stage_.depth);
        return e;
    }

    static void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, NSUInteger threads) {
        [encoder setComputePipelineState:state];
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
    }
    void dispatch_queue(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, NSUInteger offset,
                        NSUInteger group = kGroupSize) {
        [encoder setComputePipelineState:state];
        [encoder dispatchThreadgroupsWithIndirectBuffer:queues_
                                   indirectBufferOffset:offset
                                  threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }

    // Traces the rays, or shadow rays, that the kernel before has listed as they may meet something that moves.
    void trace_moving(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> kernel, NSUInteger groups) {
        if (!kernel) return;
        barrier(e);
        dispatch(e, pipelines_.prepare_moving, 1);
        barrier(e);
        dispatch_queue(e, kernel, groups);
    }

    // Traces the shadow rays that are pending, first past everything but panes and then through those. Until shade() runs,
    // nobody needs the queue of rays that it fills, so that is where the ones with panes ahead are listed, see kPaneList.
    void trace_shadows(id<MTLComputeCommandEncoder> e, std::uint32_t segment) {
        stage_.shadow_segment = segment;
        [e setBytes:&stage_ length:sizeof stage_ atIndex:kBufStage];
        dispatch_queue(e, pipelines_.shadow, offsetof(QueueState, shadow_groups));
        trace_moving(e, pipelines_.shadow_moving, offsetof(QueueState, moving_shadow_groups));
        if (!pipelines_.shadow_panes) return;
        barrier(e);
        dispatch(e, pipelines_.prepare_panes, 1);
        barrier(e);
        dispatch_queue(e, pipelines_.shadow_panes, offsetof(QueueState, pane_groups));
    }

    void encode_wave(Batch& batch, const WaveParams& wave) {
        const Pipelines& p = pipelines_;
        id<MTLComputeCommandEncoder> e = next_stage(batch, kRaygen);
        set_wave(e, wave);
        set_depth(e, 1);  // whose outgoing queue is the incoming one of depth 0
        dispatch(e, p.raygen, NSUInteger{wave.pixel_count} * wave.sample_count);

        for (std::uint32_t depth = 0; depth <= frame_.max_bounces; ++depth) {
            e = next_stage(batch, kTrace);
            set_depth(e, depth);
            dispatch(e, p.prepare, 1);
            barrier(e);
            dispatch_queue(e, p.intersect, offsetof(QueueState, ray_groups));
            trace_moving(e, p.intersect_moving, offsetof(QueueState, moving_ray_groups));
            if (depth > 0) trace_shadows(next_stage(batch, kShadow, true), light_segment(depth - 1));
            if (p.medium)
                dispatch_queue(next_stage(batch, kMedium), p.medium, offsetof(QueueState, medium_groups), kMediumGroupSize);
            if (p.medium && depth < frame_.max_bounces && (frame_.light_count > 0 || p.fog_sunlight)) {
                e = next_stage(batch, kFogShadow);
                dispatch(e, p.prepare_fog, 1);
                barrier(e);
                if (p.fog_sunlight) {
                    dispatch_queue(e, p.fog_sunlight, offsetof(QueueState, fog_sun_groups));
                    barrier(e);
                }
                if (frame_.light_count > 0) trace_shadows(e, fog_segment(depth, 0));
            }
            dispatch_queue(next_stage(batch, kShade), p.shade, offsetof(QueueState, ray_groups));
            if (!p.trace_mirrors) continue;
            e = next_stage(batch, kShadow);
            dispatch(e, p.prepare_mirrors, 1);
            barrier(e);
            dispatch_queue(e, p.trace_mirrors, offsetof(QueueState, mirror_groups));
        }
        dispatch(next_stage(batch, kAccumulate), p.accumulate, wave.pixel_count);
        if (p.accumulate_aov) {  // of other buffers, so beside it
            dispatch(batch.encoder, p.accumulate_aov, wave.pixel_count);
        }
        if (p.measure_pilot && !extra_) {  // likewise
            e = batch.encoder;
            [e setBuffer:pilot_ offset:0 atIndex:kBufPilot];
            [e setBytes:&frame_.exposure_scale length:sizeof frame_.exposure_scale atIndex:kBufStage];
            dispatch(e, p.measure_pilot, wave.pixel_count);
            [e setBytes:&frame_ length:sizeof frame_ atIndex:kBufFrame];  // for the next wave
        }
    }

    // Waits for the batch, if one is running, and adds its counters to the totals of the frame.
    void finish(Batch& batch, RenderStats& stats) {
        if (!batch.commands) return;
        id<MTLCommandBuffer> commands = batch.commands;
        batch.commands = nil;
        wait_for(commands);
        const WaveStats& w = *static_cast<const WaveStats*>(batch.stats.contents);
        stats.path_rays += w.path_rays;
        stats.shadow_rays += w.shadow_rays;
        stats.nan_count += w.nan_count;
        stats.inf_count += w.inf_count;
        stats.time_mismatch_count += w.time_mismatch_count;
        stats.light_mismatch_count += w.light_mismatch_count;

        double ms[kStageCount] = {};
        batch.timer.collect(commands, ms);
        stats.trace_ms += ms[kRaygen] + ms[kTrace] + ms[kMedium] + ms[kFogShadow] + ms[kShade] + ms[kShadow] + ms[kAccumulate];
        stats.post_ms += ms[kPresent];
        if (!stats.stage_ms) return;
        stats.stage_ms->raygen += ms[kRaygen];
        stats.stage_ms->trace += ms[kTrace];
        stats.stage_ms->medium += ms[kMedium];
        stats.stage_ms->shade += ms[kShade];
        stats.stage_ms->shadow += ms[kShadow];
        stats.stage_ms->fog_shadow += ms[kFogShadow];
        stats.stage_ms->accumulate += ms[kAccumulate];
        stats.stage_ms->tonemap += ms[kPresent];
    }

    MetalContext context_;
    MetalScene scene_{context_};
    Presenter presenter_{context_};
    FastRenderer fast_{context_};
    id<MTLLibrary> libraries_[2];  // [scene moves within the shutter]
    // By that, the features, aov, blue_noise, verify, adaptive and temporal.
    std::map<std::tuple<bool, std::uint32_t, bool, bool, bool, bool, bool>, Pipelines> compiled_;

    std::uint32_t capacity_ = 0, film_pixels_ = 0;
    id<MTLBuffer> time_, throughput_, radiance_, bsdf_pdf_, medium_, straight_, cones_, rays_[2], hits_, shadows_, queues_, film_;
    id<MTLBuffer> aov_, aov_film_;  // SurfaceAov by path and by pixel, one entry each unless asked for
    id<MTLBuffer> mirror_paths_, mirror_jobs_;  // by path, nil until a scene needs them
    id<MTLBuffer> pilot_, sample_counts_, listed_pixels_;  // see adaptive_bytes(), nil until they are wanted
    id<MTLBuffer> seen_;  // HitItem by pixel, nil until it is wanted
    // Of the scene.
    id<MTLBuffer> mirror_nodes_, mirror_triangles_, mirror_instances_;
    id<MTLBuffer> light_tree_, light_trails_;  // LightNode and u32, nil until they are wanted
    id<MTLBuffer> light_vertices_;             // LightVertex of every path, likewise
    GpuMirrors mirrors_{};
    bool mirrors_built_ = false;
    Batch batches_[2];

    // Of the frame being encoded.
    Pipelines pipelines_;
    std::uint32_t features_ = 0;
    bool aov_wanted_ = false;
    FrameParams frame_{};
    CameraMotion camera_motion_{};
    GpuWave wave_{};
    bool extra_ = false;  // is the wave one of the extra samples of adaptive sampling?
    StageParams stage_{};
    bool profile_ = false;
};

}  // namespace

std::unique_ptr<RenderBackend> make_metal_backend() {
    @autoreleasepool {
        return std::make_unique<MetalBackend>();
    }
}

}  // namespace sora::hal
