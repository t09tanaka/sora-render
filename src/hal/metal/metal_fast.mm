#include "hal/metal/metal_fast.hpp"

#include <algorithm>
#include <cstddef>

#include "fast_source.h"

namespace sora::hal {

namespace {

enum Stage { kSurfaces, kReservoirs, kPaths, kFilter, kPresent, kStageCount };

static_assert(offsetof(FastCounters, shadow_count) == kShadowCount * 4 &&
              offsetof(FastCounters, shadow_pending) == kShadowPending * 4);
static_assert(offsetof(FastCounters, extra_count) == kExtraCount * 4 &&
              offsetof(FastCounters, edge_count) == kEdgeCount * 4);
static_assert(offsetof(FastCounters, wanted_samples) == kWantedSamples * 4 &&
              offsetof(FastCounters, path_rays) == kPathRays * 4);
static_assert(offsetof(FastCounters, shadow_rays) == kShadowRays * 4 &&
              offsetof(FastCounters, nan_count) == kNanCount * 4);
static_assert(offsetof(FastCounters, inf_count) == kInfCount * 4);
static_assert(offsetof(FastCounters, time_mismatch_count) == kTimeMismatchCount * 4);

// Path slots set aside for the extra samples of a frame with history. Interiors with many lights ask
// for about one per pixel, and for a little more in the second frame of a sequence.
std::uint32_t extra_capacity(std::uint32_t pixels) { return pixels + pixels / 2 + kGroupSize; }

std::uint32_t tiles_along(std::uint32_t pixels) { return (pixels + kChangeTile - 1u) / kChangeTile; }

void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, MTLSize threads) {
    [encoder setComputePipelineState:state];
    [encoder dispatchThreads:threads
        threadsPerThreadgroup:threads.height > 1 ? MTLSizeMake(8, 8, 1) : MTLSizeMake(kGroupSize, 1, 1)];
}
void dispatch_once(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state) {
    dispatch(encoder, state, MTLSizeMake(1, 1, 1));
}
void dispatch_queue(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, id<MTLBuffer> counters,
                    NSUInteger offset) {
    [encoder setComputePipelineState:state];
    [encoder dispatchThreadgroupsWithIndirectBuffer:counters
                               indirectBufferOffset:offset
                              threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
}
void set_pass(id<MTLComputeCommandEncoder> encoder, const FastPass& pass) {
    [encoder setBytes:&pass length:sizeof pass atIndex:kFastBufPass];
}

// Where each instance of the draw list was in the state `before`, which may be null.
std::vector<PreviousTransform> previous_transforms(const scene::SceneState* before, const scene::SceneState& now) {
    const auto drawn = [](const scene::SceneState& state, std::size_t slot) -> const scene::Instance* {
        if (slot >= state.instances.size() || !state.instances[slot].value) return nullptr;
        const scene::Instance& in = *state.instances[slot].value;
        return in.visible ? &in : nullptr;  // the same rule as build_draw_list()
    };
    const auto points = [](const scene::SceneState& state, const scene::Instance& in) {
        return state.meshes[in.mesh.index].value->data.get();
    };
    std::vector<PreviousTransform> result;
    std::uint32_t old_index = 0;
    for (std::size_t slot = 0; slot < now.instances.size(); ++slot) {
        const scene::Instance* in = drawn(now, slot);
        const scene::Instance* old = before ? drawn(*before, slot) : nullptr;
        if (in) {
            PreviousTransform p{in->transform.open, in->transform.close, kNoHit};
            if (old && before->instances[slot].generation == now.instances[slot].generation &&
                points(*before, *old) == points(now, *in))
                p = {old->transform.open, old->transform.close, old_index};
            result.push_back(p);
        }
        if (old) ++old_index;
    }
    return result;
}

}  // namespace

void FastRenderer::prepare(bool moving) {
    Pipelines& p = pipelines_[moving];
    if (p.gbuffer) return;
    id<MTLLibrary> library =
        context_.compile(kFastSource, MetalContext::Math::kRelaxed, @{@"SORA_MOTION" : moving ? @1 : @0});
    const auto make = [&](NSString* name) { return context_.pipeline(library, name); };
    p.gbuffer = make(@"fast_gbuffer");
    p.mark_lights = make(@"fast_mark_lights");
    p.reservoirs = make(@"fast_reservoirs");
    p.spatial = make(@"fast_spatial");
    p.direct = make(@"fast_direct");
    p.prepare_paths = make(@"fast_prepare_paths");
    p.top_up = make(@"fast_top_up");
    p.prepare_extra = make(@"fast_prepare_extra");
    p.scatter = make(@"fast_scatter");
    p.scatter_extra = make(@"fast_scatter_extra");
    p.prepare_bounce = make(@"fast_prepare_bounce");
    p.trace = make(@"fast_trace");
    p.bounce = make(@"fast_bounce");
    p.shadow = make(@"fast_shadow");
    p.collect = make(@"fast_collect");
    p.change = make(@"fast_change");
    p.history_limit = make(@"fast_history_limit");
    p.temporal = make(@"fast_temporal");
    p.variance = make(@"fast_variance");
    p.wavelet = make(@"fast_wavelet");
    p.resolve = make(@"fast_resolve");
    p.prepare_edges = make(@"fast_prepare_edges");
    p.edges = make(@"fast_edges");
}

void FastRenderer::allocate(std::uint32_t width, std::uint32_t height, std::uint32_t spp) {
    const std::uint32_t pixels = width * height, tiles = tiles_along(width) * tiles_along(height);
    if (pixels <= pixels_ && tiles <= tile_count_ && spp <= spp_) return;
    has_history_ = false;
    pixels_ = std::max(pixels, pixels_);
    tile_count_ = std::max(tiles, tile_count_);
    spp_ = std::max(spp, spp_);
    resources_.clear();
    const auto make = [&](std::size_t bytes) {
        id<MTLBuffer> buffer = context_.buffer(bytes, MTLResourceStorageModePrivate);
        resources_.push_back(buffer);
        return buffer;
    };
    const std::size_t n = pixels_;
    for (Frame& f : frames_) {
        f.positions = make(n * sizeof(SurfacePosition));
        f.identities = make(n * sizeof(SurfaceIdentity));
        f.reservoirs = make(n * 2 * sizeof(Reservoir));
        f.history = make(n * sizeof(Accumulated));
        f.demand = make(n * sizeof(Demand));
    }
    surface_materials_ = make(n * sizeof(SurfaceMaterial));
    motion_ = make(n * sizeof(SurfaceMotion));
    tracks_ = make(n * sizeof(Track));
    initial_reservoirs_ = make(n * 2 * sizeof(Reservoir));
    const std::size_t slots = n * spp_ + extra_capacity(pixels_);
    slots_ = make(slots * sizeof(PathSlot));
    for (auto& rays : rays_) rays = make(slots * sizeof(PathRay));
    hits_ = make(slots * sizeof(PathHit));
    shadow_rays_ = make(slots * sizeof(ShadowRay));
    extra_ranges_ = make(n * sizeof(SlotRange));
    sums_ = make(n * sizeof(Accumulated));
    tiles_ = make(tile_count_ * sizeof(TileChange));
    history_limits_ = make(tile_count_ * sizeof(float));
    guides_ = make(n * sizeof(FilterGuide));
    for (auto& signal : signals_) signal = make(n * sizeof(FilteredSignal));
    edges_ = make(n * sizeof(u32));
    marks_ = make(n * sizeof(u32));
    if (params_) return;
    params_ = context_.buffer(sizeof(FastParams), MTLResourceStorageModeShared);
    bindings_ = context_.buffer(sizeof(FastBindings), MTLResourceStorageModeShared);
    counters_ = context_.buffer(sizeof(FastCounters), MTLResourceStorageModeShared);
}

// Motion vectors lead to the frame rendered last, no matter what has been uploaded since.
void FastRenderer::track_instances(const MetalScene& scene, bool history) {
    const bool still = history && scene.revision() == revision_;
    if (still && still_) return;
    previous_transforms_ =
        context_.shared_buffer(previous_transforms(history ? state_.get() : nullptr, *scene.state()));
    still_ = still;
}

FastParams FastRenderer::make_params(const RenderConfig& config, const MetalScene& scene, bool history) const {
    const FrameParams common = make_frame_params(config, *scene.state(), scene.light_count());
    FastParams f{};
    f.camera = common.camera;
    f.previous_camera = history ? previous_camera_ : common.camera;
    f.environment = common.environment;
    // Leaves a factor of 1000 between the brightest light and the end of half precision.
    const float brightest = std::max(scene.brightest_light(), max_component(common.environment));
    f.signal_scale = brightest > 0.0f ? 64.0f / brightest : 1.0f;
    f.width = config.width;
    f.height = config.height;
    f.seed = sequence_seed_;
    f.frame = frame_;
    f.first_sample = first_sample_;
    f.first_extra = (1u << 20) + frame_ * kFirstFrameSamples;  // no frame takes more than that
    f.spp = config.spp;
    f.max_bounces = config.max_bounces;
    f.light_count = common.light_count;
    // Old reservoirs name lights by their index.
    const bool same_lights = scene.light_revision() == light_revision_;
    f.flags = (history ? kFastHistory : 0u) | (config.denoise ? kFastDenoise : 0u) |
              (config.restir && history && same_lights ? kFastTemporalReuse : 0u) |
              (config.restir ? kFastSpatialReuse : 0u);
    f.fresh_samples = history ? kRevealedSamples : kFirstFrameSamples;
    f.extra_capacity = extra_capacity(config.width * config.height);
    return f;
}

void FastRenderer::bind(const MetalScene& scene) {
    const Frame& now = frames_[current_];
    const Frame& before = frames_[current_ ^ 1u];
    FastBindings& b = *static_cast<FastBindings*>(bindings_.contents);
    b.instances = scene.instances.gpuAddress;
    b.previous_transforms = previous_transforms_.gpuAddress;
    b.materials = scene.materials.gpuAddress;
    b.light_items = scene.lights.gpuAddress;
    b.lights = scene.light_triangles.gpuAddress;
    b.light_motion = scene.light_motion.gpuAddress;
    b.positions = now.positions.gpuAddress;
    b.identities = now.identities.gpuAddress;
    b.surface_materials = surface_materials_.gpuAddress;
    b.motion = motion_.gpuAddress;
    b.tracks = tracks_.gpuAddress;
    b.previous_positions = before.positions.gpuAddress;
    b.previous_identities = before.identities.gpuAddress;
    b.initial_reservoirs = initial_reservoirs_.gpuAddress;
    b.reservoirs = now.reservoirs.gpuAddress;
    b.previous_reservoirs = before.reservoirs.gpuAddress;
    b.slots = slots_.gpuAddress;
    b.extra_ranges = extra_ranges_.gpuAddress;
    b.rays[0] = rays_[0].gpuAddress;
    b.rays[1] = rays_[1].gpuAddress;
    b.hits = hits_.gpuAddress;
    b.shadow_rays = shadow_rays_.gpuAddress;
    b.sums = sums_.gpuAddress;
    b.history = now.history.gpuAddress;
    b.previous_history = before.history.gpuAddress;
    b.tiles = tiles_.gpuAddress;
    b.history_limits = history_limits_.gpuAddress;
    b.demand = now.demand.gpuAddress;
    b.previous_demand = before.demand.gpuAddress;
    b.guides = guides_.gpuAddress;
    b.signals[0] = signals_[0].gpuAddress;
    b.signals[1] = signals_[1].gpuAddress;
    b.edges = edges_.gpuAddress;
    b.marks = marks_.gpuAddress;
    b.linear = linear_.gpuAddress;
}

void FastRenderer::encode_paths(id<MTLComputeCommandEncoder> e, const Pipelines& pipes, const FastParams& f,
                                FastPass pass) {
    const MTLSize screen = MTLSizeMake(f.width, f.height, 1);
    set_pass(e, pass);
    if (pass.at_most > 0) {
        dispatch_once(e, pipes.prepare_paths);
        barrier(e);
        dispatch(e, pipes.top_up, screen);
        barrier(e);
        dispatch_once(e, pipes.prepare_extra);
        barrier(e);
        dispatch_queue(e, pipes.scatter_extra, counters_, offsetof(FastCounters, extra_groups));
    }
    if (pass.round == 0) dispatch(e, pipes.scatter, MTLSizeMake(f.width, f.height, f.spp));
    barrier(e);
    for (pass.depth = 1; pass.depth <= f.max_bounces; ++pass.depth) {
        pass.in_queue = (pass.depth - 1u) & 1u;
        set_pass(e, pass);
        dispatch_once(e, pipes.prepare_bounce);
        barrier(e);
        dispatch_queue(e, pipes.trace, counters_, offsetof(FastCounters, ray_groups));
        if (pass.depth > 1) dispatch_queue(e, pipes.shadow, counters_, offsetof(FastCounters, shadow_groups));
        barrier(e);
        dispatch_queue(e, pipes.bounce, counters_, offsetof(FastCounters, ray_groups));
        barrier(e);
    }
    dispatch(e, pipes.collect, screen);
}

void FastRenderer::render(const RenderConfig& config, const MetalScene& scene, Presenter& presenter,
                          RenderStats& stats) {
    const Pipelines& pipes = pipelines_[scene.moving()];
    const std::uint32_t pixels = config.width * config.height;
    if (config.width != width_ || config.height != height_) has_history_ = false;
    allocate(config.width, config.height, config.spp);
    linear_ = presenter.allocate(pixels);
    const bool history = config.continues && has_history_;
    if (!history) {
        sequence_seed_ = config.seed;
        frame_ = first_sample_ = 0;
    }
    track_instances(scene, history);
    const FastParams f = *static_cast<FastParams*>(params_.contents) = make_params(config, scene, history);
    bind(scene);
    std::memset(counters_.contents, 0, sizeof(FastCounters));

    id<MTLResource> scene_buffers[] = {scene.instances, previous_transforms_,  scene.materials,
                                       scene.lights,    scene.light_triangles, scene.light_motion};
    id<MTLCommandBuffer> commands = [context_.queue commandBuffer];
    timer_.begin(context_, kStageCount);
    // One encoder for each number that the statistics report. Dispatches run concurrently unless a
    // barrier separates them.
    const auto begin = [&](Stage stage) {
        id<MTLComputeCommandEncoder> e = timer_.encoder(commands, stage, MTLDispatchTypeConcurrent);
        [e useResources:resources_.data() count:resources_.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:linear_ usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResources:scene_buffers count:std::size(scene_buffers) usage:MTLResourceUsageRead];
        scene.bind_tlas(e, kFastBufTlas);
        [e setBuffer:params_ offset:0 atIndex:kFastBufParams];
        [e setBuffer:bindings_ offset:0 atIndex:kFastBufBindings];
        [e setBuffer:counters_ offset:0 atIndex:kFastBufCounters];
        [e setThreadgroupMemoryLength:kGroupSize * sizeof(TileChange) atIndex:0];  // the most any kernel needs
        [e setThreadgroupMemoryLength:16 atIndex:1];
        return e;
    };
    const MTLSize screen = MTLSizeMake(config.width, config.height, 1);

    id<MTLComputeCommandEncoder> e = begin(kSurfaces);
    dispatch(e, pipes.gbuffer, screen);
    if (f.light_count > 0) {
        barrier(e);
        dispatch(e, pipes.mark_lights, MTLSizeMake(f.light_count * 3, 1, 1));
    }
    [e endEncoding];

    e = begin(kReservoirs);
    dispatch(e, pipes.reservoirs, screen);
    barrier(e);
    dispatch(e, pipes.spatial, screen);
    barrier(e);
    dispatch(e, pipes.direct, MTLSizeMake(config.width, config.height, std::min(f.spp, 2u)));
    [e endEncoding];

    e = begin(kPaths);
    const std::uint32_t missing = config.denoise && !history && f.fresh_samples > f.spp ? f.fresh_samples - f.spp : 0u;
    const std::uint32_t rounds = 1u + (missing + f.spp - 1u) / f.spp;
    FastPass pass{};
    pass.first_slot = pixels * f.spp;
    pass.at_most = config.denoise && history ? static_cast<u32>(kMaxExtraSamples) : 0u;
    encode_paths(e, pipes, f, pass);
    for (pass.round = 1; pass.round < rounds; ++pass.round) {
        barrier(e);
        pass.first_slot = 0;
        pass.earlier = (pass.round - 1u) * f.spp;
        pass.at_most = f.spp;
        encode_paths(e, pipes, f, pass);
    }
    [e endEncoding];

    e = begin(kFilter);
    if (config.denoise) {
        dispatch(e, pipes.change, screen);
        barrier(e);
        dispatch(e, pipes.history_limit, MTLSizeMake(tiles_along(config.width), tiles_along(config.height), 1));
        barrier(e);
    }
    dispatch(e, pipes.temporal, screen);
    barrier(e);
    pass = {};
    if (config.denoise) {
        dispatch(e, pipes.variance, screen);
        barrier(e);
        pass.source = 1;
        for (u32 i = 0; i < kWaveletPasses; ++i) {
            pass.step = 1u << i;
            set_pass(e, pass);
            dispatch(e, pipes.wavelet, screen);
            barrier(e);
            pass.source ^= 1u;
        }
    }
    set_pass(e, pass);
    dispatch(e, pipes.resolve, screen);
    barrier(e);
    dispatch_once(e, pipes.prepare_edges);
    barrier(e);
    dispatch_queue(e, pipes.edges, counters_, offsetof(FastCounters, edge_groups));
    [e endEncoding];

    e = timer_.encoder(commands, kPresent, MTLDispatchTypeConcurrent);
    presenter.encode(e, config, linear_, 1);
    [e endEncoding];
    [commands commit];
    wait_for(commands);

    double ms[kStageCount] = {};
    timer_.collect(commands, ms);
    const FastCounters& c = *static_cast<const FastCounters*>(counters_.contents);
    stats.trace_ms = ms[kSurfaces] + ms[kPaths];
    stats.restir_ms = ms[kReservoirs];
    stats.denoise_ms = ms[kFilter];
    stats.post_ms = ms[kPresent];
    stats.waves = rounds;
    stats.samples = std::uint64_t{pixels} * f.spp + c.extra_samples;
    stats.path_rays = std::uint64_t{c.path_rays} + pixels;  // plus the primary rays of the G-buffer
    stats.shadow_rays = c.shadow_rays;
    stats.nan_count = c.nan_count;
    stats.inf_count = c.inf_count;
    stats.time_mismatch_count = c.time_mismatch_count;

    first_sample_ += (f.spp + 1u) & ~1u;
    ++frame_;
    has_history_ = true;
    previous_camera_ = f.camera;
    width_ = config.width;
    height_ = config.height;
    state_ = scene.state();
    revision_ = scene.revision();
    light_revision_ = scene.light_revision();
    current_ ^= 1u;
}

}  // namespace sora::hal
