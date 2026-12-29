#include "hal/metal/metal_fast.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <future>
#include <utility>

#include "fast_layers_shader.h"
#include "fast_shader.h"
#include "fast_studio_shader.h"
#include "sora/shared/filter.h"

namespace sora::hal {

namespace {

enum Stage { kSurfaces, kReservoirs, kPaths, kFilter, kPresent, kStageCount };

enum Kernel {
    kGbuffer, kMarkLights, kReservoir, kPreparePaths, kTopUp, kPrepareExtra, kScatter, kScatterExtra,
    kPrepareBounce, kTrace, kBounce, kDirect, kShadow, kFinish, kCollect, kChange, kHistoryLimit, kTemporal, kVariance,
    kWavelet, kWaveletWide, kResolve, kPrepareEdges, kEdges, kMedium, kVeil, kVeilGlass, kVeilTemporal, kVeilWavelet, kSun, kSunExtra, kKernelCount
};
constexpr const char* kKernelNames[] = {
    "gbuffer", "mark_lights", "reservoirs", "prepare_paths", "top_up", "prepare_extra", "scatter", "scatter_extra",
    "prepare_bounce", "trace", "bounce", "direct", "shadow", "finish", "collect", "change", "history_limit", "temporal",
    "variance", "wavelet", "wavelet_wide", "resolve", "prepare_edges", "edges", "medium",
    "veil", "veil_glass", "veil_temporal", "veil_wavelet", "sun", "sun_extra"};
static_assert(std::size(kKernelNames) == kKernelCount);

// Do scenes with these features have a use for a kernel?
constexpr std::uint32_t kVeilFeatures = kFeatureGlass | kFeatureFog;
bool is_needed(int kernel, std::uint32_t features) {
    if (kernel == kSun || kernel == kSunExtra) return (features & kFeatureSun) != 0;
    if (kernel == kMedium) return (features & kFeatureFog) != 0;
    if (kernel == kVeilGlass) return (features & kFeatureGlass) != 0;
    return kernel < kMedium || (features & kVeilFeatures) != 0;
}

static_assert(offsetof(FastCounters, shadow_count) == kShadowCount * 4 &&
              offsetof(FastCounters, shadow_pending) == kShadowPending * 4);
static_assert(offsetof(FastCounters, extra_count) == kExtraCount * 4 &&
              offsetof(FastCounters, edge_count) == kEdgeCount * 4);
static_assert(offsetof(FastCounters, wanted_samples) == kWantedSamples * 4 &&
              offsetof(FastCounters, path_rays) == kPathRays * 4);
static_assert(offsetof(FastCounters, shadow_rays) == kShadowRays * 4 &&
              offsetof(FastCounters, nan_count) == kNanCount * 4);
static_assert(offsetof(FastCounters, inf_count) == kInfCount * 4);
static_assert(offsetof(FastCounters, direct_count) == kDirectCount * 4);
static_assert(offsetof(FastCounters, time_mismatch_count) == kTimeMismatchCount * 4);

// PathRay has 16 bits for the number of a material.
constexpr std::size_t kMostGlass = 65535;

// Path slots set aside for the extra samples of a frame with history. A still scene asks for a fifth of
// one per pixel, a camera that turns fast for more.
std::uint32_t extra_capacity(std::uint32_t pixels) { return pixels / 2 + kGroupSize; }

std::uint32_t tiles_along(std::uint32_t pixels) { return (pixels + kChangeTile - 1u) / kChangeTile; }

// Encodes the dispatches of one frame. There is one encoder for each number that the statistics report;
// dispatches in it run concurrently unless wait() separates them. Profiling gives every dispatch an
// encoder of its own, since the hardware takes time stamps only where encoders begin and end.
class Recorder {
public:
    using Open = std::function<id<MTLComputeCommandEncoder>(int label)>;

    Recorder(Open open, const id<MTLComputePipelineState>* kernels, id<MTLBuffer> counters, bool profile)
        : open_(std::move(open)), kernels_(kernels), counters_(counters), profile_(profile) {}

    void stage(Stage stage) {
        end();
        stage_ = stage;
        if (!profile_) encoder_ = open_(stage);
    }
    void end() {
        [encoder_ endEncoding];
        encoder_ = nil;
    }
    void wait() {
        if (!profile_) barrier(encoder_);
    }
    void set(const FastPass& pass) {
        pass_ = pass;
        if (encoder_) [encoder_ setBytes:&pass_ length:sizeof pass_ atIndex:kFastBufPass];
    }
    void run(Kernel kernel, MTLSize threads) {
        run(kernel, threads, threads.height > 1 ? MTLSizeMake(16, 16, 1) : MTLSizeMake(kGroupSize, 1, 1));
    }
    void run(Kernel kernel, MTLSize threads, MTLSize group) {
        select(kernel);
        // Kernels that need many registers may not run in groups that large.
        if (group.width * group.height > kernels_[kernel].maxTotalThreadsPerThreadgroup) group = MTLSizeMake(8, 8, 1);
        [encoder_ dispatchThreads:threads threadsPerThreadgroup:group];
    }
    void run(Kernel kernel) { run(kernel, MTLSizeMake(1, 1, 1)); }
    // One thread per entry of a queue; `arguments` is the offset of its dispatch size in FastCounters.
    void run_queue(Kernel kernel, NSUInteger arguments) {
        select(kernel);
        [encoder_ dispatchThreadgroupsWithIndirectBuffer:counters_
                                    indirectBufferOffset:arguments
                                   threadsPerThreadgroup:MTLSizeMake(kGroupSize, 1, 1)];
    }
    // What the encoders were for, in their order, when profiling.
    const std::vector<std::pair<Stage, Kernel>>& log() const { return log_; }

private:
    void select(Kernel kernel) {
        if (profile_) {
            end();
            encoder_ = open_(static_cast<int>(log_.size()));
            [encoder_ setBytes:&pass_ length:sizeof pass_ atIndex:kFastBufPass];
            log_.emplace_back(stage_, kernel);
        }
        [encoder_ setComputePipelineState:kernels_[kernel]];
    }

    Open open_;
    const id<MTLComputePipelineState>* kernels_;
    id<MTLBuffer> counters_;
    bool profile_;
    Stage stage_ = kSurfaces;
    FastPass pass_{};
    id<MTLComputeCommandEncoder> encoder_;
    std::vector<std::pair<Stage, Kernel>> log_;
};

// Does the normal map of an instance bend its normals as before? The light of the frame before is held against the normals that
// its pixels keep, so a change of those would pass unseen. Other changes of a material show in the new samples.
bool same_normals(const scene::SceneState& a, const scene::Instance& x, const scene::SceneState& b, const scene::Instance& y) {
    const Material &m = *a.materials[x.material.index].value, &n = *b.materials[y.material.index].value;
    if (m.normal_tex == kNoTexture || n.normal_tex == kNoTexture) return m.normal_tex == n.normal_tex;
    return a.textures[m.normal_tex].value->data == b.textures[n.normal_tex].value->data && m.normal_strength == n.normal_strength;
}

// Where each instance of the draw list was in the state `before`, which may be null.
std::vector<PreviousTransform> previous_transforms(const scene::SceneState* before, const scene::SceneState& now) {
    const auto drawn = [](const scene::SceneState& state, std::size_t slot) -> const scene::Instance* {
        if (slot >= state.instances.size() || !state.instances[slot].value) return nullptr;
        const scene::Instance& in = *state.instances[slot].value;
        return scene::is_drawn(in) ? &in : nullptr;  // the same rule as build_draw_list()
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
                points(*before, *old) == points(now, *in) && same_normals(*before, *old, now, *in))
                p = {old->transform.open, old->transform.close, old_index};
            result.push_back(p);
        }
        if (old) ++old_index;
    }
    return result;
}

// What scene::same_lighting() and scene::same_light_samples() do not look at.
bool same_air_and_textures(const scene::SceneState& a, const scene::SceneState& b) {
    return a.environment_map == b.environment_map && a.fog == b.fog && a.textures == b.textures;
}

// Largest colour component of an image.
float brightest_texel(const scene::TextureDesc& t) {
    if (t.linear.empty()) return 1.0f;
    float most = 0.0f;
    for (std::size_t i = 0; i < t.linear.size(); ++i)
        if (i % 4 != 3) most = std::max(most, t.linear[i]);
    return most;
}

// Bytes of all buffers of allocate(): for `n` pixels with `layers` reservoirs each, `slots` paths and `tiles` tiles.
std::uint64_t frame_bytes(std::uint64_t n, std::uint64_t layers, std::uint64_t slots, std::uint64_t tiles) {
    const std::uint64_t per_frame_bytes =
        n * (sizeof(SurfacePoint) + layers * sizeof(PackedReservoir) + sizeof(Half2) + 2ULL * sizeof(History) +
             sizeof(HistoryCounts) + sizeof(Nearness) + sizeof(FilteredSignal) + sizeof(Half));
    const std::uint64_t per_slot_bytes = sizeof(PathSlot) + sizeof(PathName) + 2ULL * sizeof(PathRay) +
                                         sizeof(RayHit) + sizeof(ShadowRay) + sizeof(DirectRay);
    const std::uint64_t fixed_pixel_bytes =
        n * (sizeof(Track) + sizeof(SlotRange) + sizeof(ChainMeans) + sizeof(Nearness) + sizeof(FilterGuide) +
             sizeof(u32) + sizeof(FilteredSignal) + 2ULL * sizeof(Half2) + sizeof(Half2) + 2ULL * sizeof(u32)) +
        tiles * (sizeof(TileChange) + sizeof(HistoryLimit));
    return 2ULL * per_frame_bytes + slots * per_slot_bytes + fixed_pixel_bytes;
}

// The same for allocate_looks(), each count for one of the things that a scene may need.
std::uint64_t look_bytes(std::uint64_t looks, std::uint64_t points, std::uint64_t veils) {
    return 2ULL * (looks * sizeof(PixelLook) + points * sizeof(SeenPoint) + veils * (sizeof(VeilHistory) + sizeof(Half4)));
}

}  // namespace

std::uint64_t FastRenderer::estimate(const RenderConfig& config, std::uint32_t features, std::uint64_t instances) {
    const std::uint64_t pixels = std::uint64_t{config.width} * config.height;
    const std::uint64_t slots = pixels * config.spp + extra_capacity(static_cast<std::uint32_t>(pixels));
    return frame_bytes(pixels, std::min(config.spp, 2u), slots,
                       std::uint64_t{tiles_along(config.width)} * tiles_along(config.height)) +
           look_bytes(features != 0 ? pixels : 0, (features & kFeatureGlass) ? pixels : 0,
                      (features & kVeilFeatures) ? pixels : 0) +
           MetalContext::buffer_size(instances * sizeof(PreviousTransform));
}

void FastRenderer::prepare(bool moving, std::uint32_t features) {
    features_ = features;
    std::vector<id<MTLComputePipelineState>>& kernels_of_scene = kernels_[{moving, features}];
    if (!kernels_of_scene.empty()) return;
    const int build = (features & kFeatureCoating) != 0                                                       ? 2
                      : (features & (kFeatureNormalMaps | kFeatureSun | kFeatureSpots | kFeatureHidden)) != 0 ? 1
                                                                                                             : 0;
    if (!libraries_[build][moving]) {
        const Shader& shader = build == 2 ? kFastLayersShader : build == 1 ? kFastStudioShader : kFastShader;
        libraries_[build][moving] = context_.compile(shader, MetalContext::Math::kRelaxed, moving);
    }
    id<MTLLibrary> library = libraries_[build][moving];
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&features type:MTLDataTypeUInt atIndex:kConstantFeatures];
    // Side by side: on a machine that has never seen these kernels each takes a while. After that the system
    // keeps what it has compiled, and all of this is a matter of milliseconds.
    std::vector<std::future<id<MTLComputePipelineState>>> pending;
    for (int k = 0; k < kKernelCount; ++k)
        pending.push_back(std::async(std::launch::async, [this, library, constants, features, k] {
            @autoreleasepool {
                if (!is_needed(k, features)) return id<MTLComputePipelineState>(nil);
                return context_.pipeline(library, [@"fast_" stringByAppendingString:@(kKernelNames[k])], constants);
            }
        }));
    std::vector<id<MTLComputePipelineState>> kernels;
    for (auto& pipeline : pending) kernels.push_back(pipeline.get());
    for (id<MTLComputePipelineState> kernel : kernels)
        if (kernel && kernel.maxTotalThreadsPerThreadgroup < kGroupSize)
            throw std::runtime_error(std::string("this GPU cannot run the kernel ") + kernel.label.UTF8String);
    kernels_of_scene = std::move(kernels);
}

void FastRenderer::allocate(std::uint32_t width, std::uint32_t height, std::uint32_t spp) {
    const std::uint64_t pixels64 = std::uint64_t{width} * height;
    const std::uint64_t tiles64 = std::uint64_t{tiles_along(width)} * tiles_along(height);
    if (pixels64 > std::numeric_limits<std::uint32_t>::max() || tiles64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("FastRenderer: image dimensions exceed 32-bit pixel index range");
    }
    const std::uint32_t pixels = static_cast<std::uint32_t>(pixels64);
    const std::uint32_t tiles = static_cast<std::uint32_t>(tiles64);
    const std::uint64_t needed_slots = pixels64 * spp + extra_capacity(pixels);
    if (pixels <= pixels_ && tiles <= tile_count_ && std::min(spp, 2u) <= layers_ && needed_slots <= slot_count_) return;
    const std::uint32_t most_pixels = std::max(pixels, pixels_), most_tiles = std::max(tiles, tile_count_),
                        layers = std::max(std::min(spp, 2u), layers_);
    const std::uint64_t n = most_pixels;
    // Not the most pixels times the most samples: a large image at 1 spp and a small one at 1024 would need far more
    // room together than either of them.
    const std::uint64_t slots = std::max(needed_slots, slot_count_);

    // Pre-flight check before allocating a single wired Metal buffer, so huge --spp / resolution
    // combinations fail immediately instead of exhausting system wired memory.
    context_.check_budget(frame_bytes(n, layers, slots, most_tiles), "FastRenderer");

    // What there is stays in use until all of the new ones exist.
    std::vector<std::pair<id<MTLBuffer> __strong*, id<MTLBuffer>>> made;
    std::vector<id<MTLResource>> resources;
    const auto make = [&](id<MTLBuffer> __strong& buffer, std::size_t bytes) {
        made.emplace_back(&buffer, context_.buffer(bytes, MTLResourceStorageModePrivate));
        resources.push_back(made.back().second);
    };
    const auto make_shared = [&](id<MTLBuffer> __strong& buffer, std::size_t bytes) {
        if (!buffer) made.emplace_back(&buffer, context_.buffer(bytes, MTLResourceStorageModeShared));
    };
    for (Frame& f : frames_) {
        make(f.surfaces, n * sizeof(SurfacePoint));
        make(f.reservoirs, n * layers * sizeof(PackedReservoir));
        make(f.direct, n * sizeof(Half2));
        make(f.diffuse_history, n * sizeof(History));
        make(f.specular_history, n * sizeof(History));
        make(f.counts, n * sizeof(HistoryCounts));
        make(f.nearness, n * sizeof(Nearness));
        make(f.signals, n * sizeof(FilteredSignal));
        make(f.needed, n * sizeof(Half));
    }
    make(tracks_, n * sizeof(Track));
    make(slots_, slots * sizeof(PathSlot));
    make(names_, slots * sizeof(PathName));
    for (auto& rays : rays_) make(rays, slots * sizeof(PathRay));
    make(hits_, slots * sizeof(RayHit));
    make(shadow_rays_, slots * sizeof(ShadowRay));
    make(direct_rays_, slots * sizeof(DirectRay));
    make(extra_ranges_, n * sizeof(SlotRange));
    make(means_, n * sizeof(ChainMeans));
    make(sum_nearness_, n * sizeof(Nearness));
    make(tiles_, most_tiles * sizeof(TileChange));
    make(history_limits_, most_tiles * sizeof(HistoryLimit));
    make(guides_, n * sizeof(FilterGuide));
    make(lobes_, n * sizeof(u32));
    make(scratch_signals_, n * sizeof(FilteredSignal));
    for (auto& deviation : deviations_) make(deviation, n * sizeof(Half2));
    make(samples_, n * sizeof(Half2));
    make(edges_, n * sizeof(u32));
    make(marks_, n * sizeof(u32));
    make_shared(params_, sizeof(FastParams));
    make_shared(bindings_, sizeof(FastBindings));
    make_shared(counters_, sizeof(FastCounters));

    for (const auto& [buffer, value] : made) *buffer = value;
    resources_ = std::move(resources);
    pixels_ = most_pixels;
    tile_count_ = most_tiles;
    layers_ = layers;
    slot_count_ = slots;
    has_history_ = false;
}

// The buffers that only some scenes need. Like allocate(), this keeps what there is until all of the new ones exist.
void FastRenderer::allocate_looks(std::uint32_t pixels) {
    const bool glass = (features_ & kFeatureGlass) != 0, veil = (features_ & kVeilFeatures) != 0;
    const std::uint32_t looks = features_ != 0 ? pixels : 0u, points = glass ? pixels : 0u, veils = veil ? pixels : 0u;
    if (looks <= look_pixels_ && points <= point_pixels_ && veils <= veil_pixels_) return;
    const std::uint64_t look_count = std::max(looks, look_pixels_), point_count = std::max(points, point_pixels_),
                        veil_count = std::max(veils, veil_pixels_);
    context_.check_budget(look_bytes(look_count, point_count, veil_count), "FastRenderer");
    Look made[2];
    id<MTLBuffer> new_veil[2];
    std::vector<id<MTLResource>> resources;
    const auto make = [&](id<MTLBuffer> __strong& buffer, std::size_t bytes) {
        if (bytes == 0) return;
        buffer = context_.buffer(bytes, MTLResourceStorageModePrivate);
        resources.push_back(buffer);
    };
    for (Look& l : made) {
        make(l.looks, look_count * sizeof(PixelLook));
        make(l.points, point_count * sizeof(SeenPoint));
        make(l.veil_history, veil_count * sizeof(VeilHistory));
    }
    for (auto& v : new_veil) make(v, veil_count * sizeof(Half4));
    for (int i : {0, 1}) {
        looks_[i] = made[i];
        veil_[i] = new_veil[i];
    }
    look_resources_ = std::move(resources);
    look_pixels_ = static_cast<std::uint32_t>(look_count);
    point_pixels_ = static_cast<std::uint32_t>(point_count);
    veil_pixels_ = static_cast<std::uint32_t>(veil_count);
    has_history_ = false;
}

// Brightest of the light that textures, the environment map and fog bring into a scene.
float FastRenderer::brightest_extra(const scene::SceneState& state) {
    if (features_ == 0) return 0.0f;
    std::map<std::shared_ptr<const scene::TextureDesc>, float> known;
    const auto brightest = [&](const std::shared_ptr<const scene::TextureDesc>& image) {
        const auto old = brightest_texels_.find(image);
        return known.try_emplace(image, old != brightest_texels_.end() ? old->second : brightest_texel(*image)).first->second;
    };
    float most = max_component(state.fog.inscatter_radiance);
    // A sun may be a thousand times as bright as all the rest of the sky. There is that much room at the upper end of half
    // precision, while the rest would drown at the lower one.
    if (state.environment_map) most = std::max(most, brightest(state.environment_map) / 64.0f);
    for (const auto& slot : state.materials)
        if (slot.value && slot.value->emission_tex != kNoTexture && !is_black(slot.value->emission))
            most = std::max(most, max_component(slot.value->emission) *
                                      brightest(state.textures[slot.value->emission_tex].value->data));
    brightest_texels_ = std::move(known);
    return most;
}

// Motion vectors lead to the frame rendered last, no matter what has been uploaded since.
void FastRenderer::track_instances(const MetalScene& scene, bool history, bool same) {
    if (same && still_) return;
    previous_transforms_ =
        context_.shared_buffer(previous_transforms(history ? state_.get() : nullptr, *scene.state()));
    still_ = same;
}

FastParams FastRenderer::make_params(const RenderConfig& config, const MetalScene& scene, bool history, bool same,
                                     bool known_light) const {
    const FrameParams common = make_frame_params(config, *scene.state(), scene.light_count());
    FastParams f{};
    f.camera = common.camera;
    f.previous_camera = history ? previous_camera_ : common.camera;
    f.environment = common.environment;
    // Leaves a factor of 1000 between the brightest light and the end of half precision.
    // The sun gets the same room as the brightest texel of an environment map.
    const float brightest = std::max({scene.brightest_light(), max_component(common.environment), brightest_extra_,
                                      max_component(scene.sky.sun_radiance) / 64.0f});
    f.signal_scale = brightest > 0.0f ? 64.0f / brightest : 1.0f;
    f.previous_signal_scale = history ? previous_signal_scale_ : f.signal_scale;
    f.width = config.width;
    f.height = config.height;
    f.seed = sequence_seed_;
    f.frame = frame_;
    f.first_sample = first_sample_;
    f.previous_first_sample = first_sample_ - previous_spp_;
    f.previous_layers = std::min(previous_spp_, 2u);
    f.spp = config.spp;
    f.max_bounces = config.max_bounces;
    f.light_count = common.light_count;
    const std::uint32_t steps = scene.moving() ? kLightSteps : 1u;
    f.light_bands = std::clamp(kLightThreads / std::max(f.light_count * kLightParts * steps, 1u), 16u / kLightParts, 2048u);
    // Old reservoirs name lights by their index.
    const bool same_lights = same || scene.light_revision() == light_revision_;
    const bool same_samples = history && same_lights && scene::same_light_samples(*state_, *scene.state()) &&
                              same_air_and_textures(*state_, *scene.state());
    f.flags = (history ? kFastHistory : 0u) | (config.denoise ? kFastDenoise : 0u) |
              (config.restir && same_samples ? kFastTemporalReuse : 0u) |
              (config.restir ? kFastSpatialReuse : 0u) | (history && same_lights ? kFastSameLights : 0u) |
              (config.denoise && history && quiet_frames_ >= kSettlingFrames ? kFastSettled : 0u) |
              (config.denoise && known_light ? kFastKnownLight : 0u);
    if (features_ != 0 && history &&
        (same || (scene::same_lighting(*state_, *scene.state()) && same_air_and_textures(*state_, *scene.state()))))
        f.flags |= kFastSameAir;
    f.fresh_samples = history ? kRevealedSamples : config.hidden ? kHiddenFirstSamples : kFirstFrameSamples;
    f.extra_capacity = extra_capacity(config.width * config.height);
    f.environment_tex = common.environment_tex;
    f.veil_samples = config.denoise && !history ? std::max(kFirstVeilSamples, config.spp) : kVeilSamples * config.spp;
    f.fog = scene.state()->fog;
    f.sky = scene.sky;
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
    b.light_table = scene.light_table.gpuAddress;
    b.light_motion = scene.light_motion.gpuAddress;
    b.surfaces = now.surfaces.gpuAddress;
    b.previous_surfaces = before.surfaces.gpuAddress;
    b.tracks = tracks_.gpuAddress;
    b.reservoirs = now.reservoirs.gpuAddress;
    b.previous_reservoirs = before.reservoirs.gpuAddress;
    b.direct = now.direct.gpuAddress;
    b.previous_direct = before.direct.gpuAddress;
    b.slots = slots_.gpuAddress;
    b.names = names_.gpuAddress;
    b.extra_ranges = extra_ranges_.gpuAddress;
    b.rays[0] = rays_[0].gpuAddress;
    b.rays[1] = rays_[1].gpuAddress;
    b.hits = hits_.gpuAddress;
    b.shadow_rays = shadow_rays_.gpuAddress;
    b.direct_rays = direct_rays_.gpuAddress;
    b.means = means_.gpuAddress;
    b.sum_nearness = sum_nearness_.gpuAddress;
    b.diffuse_history = now.diffuse_history.gpuAddress;
    b.specular_history = now.specular_history.gpuAddress;
    b.previous_diffuse_history = before.diffuse_history.gpuAddress;
    b.previous_specular_history = before.specular_history.gpuAddress;
    b.counts = now.counts.gpuAddress;
    b.previous_counts = before.counts.gpuAddress;
    b.nearness = now.nearness.gpuAddress;
    b.previous_nearness = before.nearness.gpuAddress;
    b.tiles = tiles_.gpuAddress;
    b.history_limits = history_limits_.gpuAddress;
    b.previous_signals = before.signals.gpuAddress;
    b.needed = now.needed.gpuAddress;
    b.previous_needed = before.needed.gpuAddress;
    b.guides = guides_.gpuAddress;
    b.lobes = lobes_.gpuAddress;
    b.signals[kFinalSignal ^ 1u] = scratch_signals_.gpuAddress;
    b.signals[kFinalSignal] = now.signals.gpuAddress;
    for (int i : {0, 1}) b.deviations[i] = deviations_[i].gpuAddress;
    b.samples = samples_.gpuAddress;
    b.edges = edges_.gpuAddress;
    b.marks = marks_.gpuAddress;
    b.linear = linear_.gpuAddress;
    const Look &look = looks_[current_], &old_look = looks_[current_ ^ 1u];
    b.textures = scene.textures.gpuAddress;
    b.looks = look.looks.gpuAddress;
    b.previous_looks = old_look.looks.gpuAddress;
    b.points = look.points.gpuAddress;
    b.previous_points = old_look.points.gpuAddress;
    b.veil[0] = veil_[0].gpuAddress;
    b.veil[1] = veil_[1].gpuAddress;
    b.veil_history = look.veil_history.gpuAddress;
    b.previous_veil_history = old_look.veil_history.gpuAddress;
    b.profiles = scene.profiles.gpuAddress;
}

// One round of samples, from their first scattered rays to the sums of their pixels.
static void encode_paths(Recorder& gpu, const FastParams& f, FastPass pass, bool fog, bool sun) {
    gpu.set(pass);
    if (pass.at_most > 0) {
        gpu.run(kPrepareExtra);
        gpu.wait();
        gpu.run_queue(kScatterExtra, offsetof(FastCounters, extra_groups));
    }
    if (pass.round == 0) gpu.run(kScatter, MTLSizeMake(f.width, f.height, f.spp), MTLSizeMake(32, 16, 1));
    gpu.wait();
    const u32 single = std::min(f.max_bounces, kSingleBounces);
    for (pass.depth = 1; pass.depth <= f.max_bounces; ++pass.depth) {
        pass.in_queue = (pass.depth - 1u) & 1u;
        gpu.set(pass);
        gpu.run(kPrepareBounce);
        gpu.wait();
        if (pass.depth <= single) gpu.run_queue(kTrace, offsetof(FastCounters, ray_groups));
        if (pass.depth > 1) gpu.run_queue(kShadow, offsetof(FastCounters, shadow_groups));
        gpu.wait();
        if (fog && pass.depth <= single) {
            gpu.run_queue(kMedium, offsetof(FastCounters, ray_groups));
            gpu.wait();
        }
        gpu.run_queue(pass.depth <= single ? kBounce : kFinish, offsetof(FastCounters, ray_groups));
        // The last paths are few, but each takes its time. The light samples of the first hits, of which there are
        // many, have waited for this: together they keep the GPU busy. The long ones have to start first.
        if (pass.depth == f.max_bounces || pass.depth > single)
            gpu.run_queue(kDirect, offsetof(FastCounters, direct_groups));
        gpu.wait();
        if (pass.depth > single) break;
    }
    // The sun adds to the slots of which fast_direct() has put out some.
    if (sun && f.max_bounces > 0u) {
        if (pass.at_most > 0) gpu.run_queue(kSunExtra, offsetof(FastCounters, extra_groups));
        if (pass.round == 0) gpu.run(kSun, MTLSizeMake(f.width, f.height, f.spp), MTLSizeMake(32, 16, 1));
        gpu.wait();
    }
}

void FastRenderer::render(const RenderConfig& config, const MetalScene& scene, Presenter& presenter,
                          RenderStats& stats) {
    const std::uint32_t pixels = config.width * config.height;
    if (config.width != width_ || config.height != height_) has_history_ = false;
    if ((features_ & kFeatureGlass) != 0 && scene.state()->materials.size() > kMostGlass)
        throw std::invalid_argument("the fast mode takes at most 65535 materials in a scene with glass");
    allocate(config.width, config.height, config.spp);
    allocate_looks(pixels);
    linear_ = presenter.allocate(pixels);
    // Light that has been scattered more or less often than now, or that was never filtered, is of no use.
    const bool history = config.continues && has_history_ && config.max_bounces == previous_max_bounces_ &&
                         config.denoise == previous_denoise_ && features_ == previous_features_;
    has_history_ = false;  // until this frame is done
    if (!history) {
        sequence_seed_ = config.seed;
        frame_ = first_sample_ = 0;
    }
    // Is this the scene of the previous frame, apart from the camera? What has been uploaded in between does
    // not matter. A sequence starts with a history that knows no other scene.
    const bool same = history && scene::same_world(*state_, *scene.state());
    // Does the previous frame show how surfaces are lit now? The first change after a rest may be anything, such as
    // a door that is suddenly shut. Changes in every frame are motion, which it shows one step behind.
    const bool known_light =
        config.max_bounces >= kUncutBounces &&
        (same || (history && quiet_frames_ == 0 && scene::same_lighting(*state_, *scene.state()) &&
                  same_air_and_textures(*state_, *scene.state())));
    quiet_frames_ = !history ? kSettlingFrames : same ? quiet_frames_ + 1 : 0;
    track_instances(scene, history, same);
    if (!same) brightest_extra_ = brightest_extra(*scene.state());
    const FastParams f = make_params(config, scene, history, same, known_light);
    *static_cast<FastParams*>(params_.contents) = f;
    bind(scene);
    std::memset(counters_.contents, 0, sizeof(FastCounters));

    id<MTLResource> scene_buffers[] = {scene.instances,       previous_transforms_, scene.materials,   scene.lights,
                                       scene.light_triangles, scene.light_table,    scene.light_motion, scene.textures,
                                       scene.profiles};
    id<MTLCommandBuffer> commands = [context_.queue commandBuffer];
    const bool profile = config.profile && history;  // a first frame has too many dispatches for the timer
    timer_.begin(context_, profile ? 1000 : kStageCount);
    const auto open = [&](int label) {
        id<MTLComputeCommandEncoder> e = timer_.encoder(commands, label, MTLDispatchTypeConcurrent);
        [e useResources:resources_.data() count:resources_.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        if (features_ != 0)
            [e useResources:look_resources_.data()
                      count:look_resources_.size()
                      usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:linear_ usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResources:scene_buffers count:std::size(scene_buffers) usage:MTLResourceUsageRead];
        scene.bind_tlas(e, kFastBufTlas);
        [e setBuffer:params_ offset:0 atIndex:kFastBufParams];
        [e setBuffer:bindings_ offset:0 atIndex:kFastBufBindings];
        [e setBuffer:counters_ offset:0 atIndex:kFastBufCounters];
        // The most that any kernel needs.
        for (NSUInteger i : {0, 1}) [e setThreadgroupMemoryLength:kGroupSize * sizeof(TileChange) atIndex:i];
        return e;
    };
    Recorder gpu(open, kernels_.at({scene.moving(), features_}).data(), counters_, profile);
    const bool fog = (features_ & kFeatureFog) != 0, veil = (features_ & kVeilFeatures) != 0;
    const bool sun = (features_ & kFeatureSun) != 0;
    const MTLSize screen = MTLSizeMake(config.width, config.height, 1);
    double ms[kStageCount] = {};
    // The many samples of a first frame take seconds in a scene with everything, and the system stops commands that keep
    // the screen waiting for that long. So there each round is a piece of work of its own.
    const auto submit = [&](Stage next) {
        gpu.end();
        [commands commit];
        wait_for(commands);
        timer_.collect(commands, ms);
        commands = [context_.queue commandBuffer];
        timer_.begin(context_, kStageCount);
        gpu.stage(next);
    };

    const std::uint32_t missing = config.denoise && !history && f.fresh_samples > f.spp ? f.fresh_samples - f.spp : 0u;
    const std::uint32_t rounds = 1u + (missing + f.spp - 1u) / f.spp;
    FastPass pass{};
    pass.first_slot = pixels * f.spp;
    pass.at_most = config.denoise && history ? static_cast<u32>(kMaxExtraSamples) : 0u;

    gpu.stage(kSurfaces);
    gpu.set(pass);
    gpu.run(kPreparePaths);
    gpu.run(kGbuffer, screen);

    gpu.stage(kReservoirs);
    gpu.set(pass);
    if (f.light_count > 0)  // at its own pace
        gpu.run(kMarkLights, MTLSizeMake(f.light_count * kLightParts, (scene.moving() ? kLightSteps : 1) * f.light_bands, 1));
    if (pass.at_most > 0) gpu.run(kTopUp, screen);
    gpu.run(kReservoir, screen);
    if (veil) gpu.run(kVeil, screen);
    if (is_needed(kVeilGlass, features_)) gpu.run(kVeilGlass, screen);

    const bool in_pieces = rounds > 1 && features_ != 0;
    if (in_pieces) submit(kPaths);
    else gpu.stage(kPaths);
    encode_paths(gpu, f, pass, fog, sun);
    for (u32 round = 1; round < rounds; ++round) {
        if (in_pieces) {
            submit(kPaths);
            gpu.set(pass);
        }
        gpu.run(kCollect, screen);
        gpu.wait();
        pass.round = round;
        pass.first_slot = 0;
        pass.earlier = (pass.round - 1u) * f.spp;
        pass.at_most = f.spp;
        gpu.set(pass);
        gpu.run(kPreparePaths);
        gpu.wait();
        gpu.run(kTopUp, screen);
        gpu.wait();
        encode_paths(gpu, f, pass, fog, sun);
    }

    if (in_pieces) submit(kFilter);
    else gpu.stage(kFilter);
    gpu.set(pass);  // the last round is still in its slots
    if (config.denoise && history && (f.flags & kFastSettled) == 0u) {
        // One group is one tile, however low the image is.
        gpu.run(kChange, screen, MTLSizeMake(kChangeTile, kChangeTile, 1));
        gpu.wait();
        gpu.run(kHistoryLimit, MTLSizeMake(tiles_along(config.width), tiles_along(config.height), 1));
        gpu.wait();
    }
    gpu.run(kTemporal, screen);
    if (veil && config.denoise) gpu.run(kVeilTemporal, screen);
    gpu.wait();
    pass = {};
    if (config.denoise) {
        gpu.run(kVariance, screen);
        gpu.wait();
        pass.source = 1;
        for (u32 i = 0; i < kWaveletPasses; ++i) {
            pass.step = 1u << i;
            pass.correlation = pass_correlation(i);
            gpu.set(pass);
            gpu.run(pass_is_wide(i) ? kWaveletWide : kWavelet, screen);
            if (veil) gpu.run(kVeilWavelet, screen);
            gpu.wait();
            pass.source ^= 1u;
        }
    }
    gpu.set(pass);
    gpu.run(kResolve, screen);
    if (!config.hidden) {
        gpu.wait();
        gpu.run(kPrepareEdges);
        gpu.wait();
        gpu.run_queue(kEdges, offsetof(FastCounters, edge_groups));
    }
    gpu.end();
    if (!config.hidden) {
        const int label = profile ? static_cast<int>(gpu.log().size()) : kPresent;
        id<MTLComputeCommandEncoder> e = timer_.encoder(commands, label, MTLDispatchTypeConcurrent);
        presenter.encode(e, config, linear_, 1, f.camera);
        [e endEncoding];
    }
    [commands commit];
    wait_for(commands);

    if (profile) {
        std::vector<double> times(gpu.log().size() + 1);
        timer_.collect(commands, times.data());
        double kernel_ms[kKernelCount] = {};
        for (std::size_t i = 0; i < gpu.log().size(); ++i) {
            ms[gpu.log()[i].first] += times[i];
            kernel_ms[gpu.log()[i].second] += times[i];
        }
        ms[kPresent] = times.back();  // zero if there was nothing to present
        for (int k = 0; k < kKernelCount; ++k)
            if (is_needed(k, features_)) stats.kernel_ms.push_back({kKernelNames[k], kernel_ms[k]});
    } else {
        timer_.collect(commands, ms);
    }
    const FastCounters& c = *static_cast<const FastCounters*>(counters_.contents);
    stats.trace_ms = ms[kSurfaces] + ms[kPaths];
    stats.restir_ms = ms[kReservoirs];
    stats.denoise_ms = ms[kFilter];
    stats.post_ms = ms[kPresent];
    stats.waves = rounds;
    stats.samples = std::uint64_t{pixels} * f.spp + c.extra_samples;
    stats.path_rays = c.all_path_rays + c.path_rays + pixels;  // plus the primary rays of the G-buffer
    stats.shadow_rays = c.all_shadow_rays + c.shadow_rays;
    stats.nan_count = c.nan_count;
    stats.inf_count = c.inf_count;
    stats.time_mismatch_count = c.time_mismatch_count;

    ++frame_;
    first_sample_ += f.spp;
    previous_spp_ = f.spp;
    has_history_ = true;
    previous_max_bounces_ = f.max_bounces;
    previous_denoise_ = config.denoise;
    previous_features_ = features_;
    previous_camera_ = f.camera;
    previous_signal_scale_ = f.signal_scale;
    width_ = config.width;
    height_ = config.height;
    state_ = scene.state();
    light_revision_ = scene.light_revision();
    current_ ^= 1u;
}

}  // namespace sora::hal
