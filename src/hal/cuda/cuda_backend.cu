#include "hal/cuda/cuda_backend.hpp"
#include "sora/shared/film.h"
#include "sora/shared/tonemap.h"

namespace sora::hal::gpu {

void Timer::mark(Stage stage) {
    check(cudaGetLastError());
    if (stages_.size() == 256) collect();
    if (stages_.size() == events_.size()) {
        cudaEvent_t event;
        check(cudaEventCreate(&event));
        events_.push_back(event);
    }
    check(cudaEventRecord(events_[stages_.size()]));
    stages_.push_back(stage);
}

void Timer::collect() {
    const auto last = stages_.size() - 1;
    check(cudaEventSynchronize(events_[last]));
    for (std::size_t i = 1; i <= last; ++i) {
        float ms;
        check(cudaEventElapsedTime(&ms, events_[i - 1], events_[i]));
        ms_[stages_[i]] += ms;
    }
    std::swap(events_[0], events_[last]);
    stages_.resize(1);
}

void Timer::finish(RenderStats& stats, const RenderConfig& c) {
    collect();
    stats.trace_ms = ms_[Primary] + ms_[Raygen] + ms_[Trace] + ms_[Shade] + ms_[Shadow] + ms_[Accumulate] +
                     ms_[Coverage];  // primary rays, too
    stats.restir_ms = ms_[Resample];
    stats.denoise_ms = ms_[Temporal] + ms_[Atrous];
    stats.post_ms = ms_[Post];
    if (!c.profile) return;
    if (c.mode == RenderMode::kPathTrace) {
        stats.stage_ms = StageTimes{.raygen = ms_[Raygen], .trace = ms_[Trace], .shade = ms_[Shade],
                                    .shadow = ms_[Shadow], .accumulate = ms_[Accumulate], .tonemap = ms_[Post]};
    } else {
        constexpr const char* names[] = {"raygen", "intersect", "shade", "shadow", "accumulate", "primary",
                                         "reservoirs", "temporal", "atrous", "coverage", "present"};
        for (int i = 0; i < Stages; ++i)
            if (ms_[i] > 0) stats.kernel_ms.push_back({names[i], ms_[i]});
    }
}

namespace {

struct Display {
    const Vec3* lut;
    u32 size;
    Vec3 lo, hi;
    float grain;
    u32 film;
};

__global__ void present(FrameData f, Display look, std::uint8_t* rgba) {
    const u32 i = index();
    const auto p = f.params;
    if (i >= p.width * p.height) return;
    if (!valid(f.film[i], f.counts)) f.film[i] = vec3(0);
    if (!rgba) return;
    Vec3 color = display_transform(look.film, f.film[i], p.exposure_scale);
    if (look.lut) {
        const u32 n = look.size;
        const auto x = lut_axis(color.x, look.lo.x, look.hi.x, n);
        const auto y = lut_axis(color.y, look.lo.y, look.hi.y, n);
        const auto z = lut_axis(color.z, look.lo.z, look.hi.z, n);
        const Vec3* c = look.lut + (z.index * n + y.index) * n + x.index;
        color = lut_trilinear(c[0], c[1], c[n], c[n + 1], c[n * n], c[n * n + 1], c[n * n + n],
                              c[n * n + n + 1], x.fraction, y.fraction, z.fraction);
    }
    if (look.grain > 0)
        color = film_grain(color, look.grain, p.seed, i % p.width, i / p.width, p.height);
    rgba[4 * i] = quantize_unorm8(color.x);
    rgba[4 * i + 1] = quantize_unorm8(color.y);
    rgba[4 * i + 2] = quantize_unorm8(color.z);
    rgba[4 * i + 3] = 255;
}

class Backend final : public RenderBackend {
public:
    const char* name() const override { return "cuda"; }

    UploadStats upload_snapshot(const scene::Snapshot& snapshot) override { return geometry_.upload(snapshot); }

    void render(const RenderConfig& c, RenderOutput& out) override {
        validate(c);
        if (has_optics(c.look))
            throw std::invalid_argument("the cuda backend has no bloom, halation, vignette or chromatic aberration");
        if (c.temporal) throw std::invalid_argument("the cuda backend has no temporal reuse in the path tracing mode");
        if (c.aov) throw std::invalid_argument("the cuda backend has no albedo and normal images");
        if (c.adaptive) throw std::invalid_argument("the cuda backend has no adaptive sampling");
        if (c.manifold_nee) throw std::invalid_argument("the cuda backend has no light samples by way of mirrors");
        if (!geometry_.state) throw std::logic_error("render() called before upload_snapshot()");
        if (scene::features(*geometry_.state) != 0)
            throw std::invalid_argument("the cuda backend does not support textures, holes, glass, environment maps, "
                                        "fog, layered materials, a sun, spots, materials with camera_visible off or a camera that moves while the shutter is open");
        const auto start = std::chrono::steady_clock::now();
        const u32 n = c.width * c.height;
        out = {};
        out.width = c.width;
        out.height = c.height;
        auto& stats = out.stats;
        FrameData f{make_frame_params(c, *geometry_.state, geometry_.light_count), geometry_.world(),
                    counters_.reserve(1), film_.reserve(n)};
        check(cudaMemset(f.counts, 0, sizeof(Counters)));
        Display display{};
        display.grain = c.look.grain;
        display.film = c.look.film;
        if (c.look.lut && !c.hidden) {
            const auto& l = *c.look.lut;
            lut_.upload(l.table);
            display = {lut_.get(), l.size, l.domain_min, l.domain_max, display.grain, display.film};
        }
        auto* pixels = c.hidden ? nullptr : rgba_.reserve(4 * n);
        Timer timer;
        if (c.mode == RenderMode::kFast) {
            render_fast(f, c, geometry_, fast_, timer, stats);
        } else {
            fast_.state.reset();
            if (c.light_tree && scene::wants_light_tree(geometry_.light_count)) {
                geometry_.sync_light_tree();
                f.world.light_tree = geometry_.light_tree.get();
                f.world.light_trails = geometry_.light_trails.get();
            }
            trace_paths(f, c, workspace_, timer, stats);
        }
        present<<<blocks(n), threads>>>(f, display, pixels);
        timer.mark(Post);
        timer.finish(stats, c);
        if (!c.hidden) {
            out.linear.resize(n);
            out.rgba8.resize(4 * n);
            film_.read(out.linear.data(), n);
            rgba_.read(out.rgba8.data(), 4 * n);
            stats.mean_luminance = mean_luminance(out.linear);
        }
        Counters counts;
        counters_.read(&counts, 1);
        if (c.mode == RenderMode::kFast) stats.samples = counts.samples;
        stats.path_rays = counts.paths;
        stats.shadow_rays = counts.shadows;
        stats.nan_count = counts.nan;
        stats.inf_count = counts.inf;
        stats.time_mismatch_count = counts.mismatch;
        stats.light_mismatch_count = counts.light_mismatch;
        stats.peak_gpu_bytes = geometry_.bytes() + workspace_.bytes() + fast_.bytes() + counters_.bytes() +
                               film_.bytes() + lut_.bytes() + rgba_.bytes();
        stats.render_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }

private:
    Geometry geometry_;
    Workspace workspace_;
    Fast fast_;
    Buffer<Counters> counters_;
    Buffer<Vec3> film_, lut_;
    Buffer<std::uint8_t> rgba_;
};

}  // namespace
}  // namespace sora::hal::gpu

namespace sora::hal {
std::unique_ptr<RenderBackend> make_cuda_backend() {
    int count = 0;
    gpu::check(cudaGetDeviceCount(&count));
    if (!count) throw std::runtime_error("no CUDA device");
    return std::make_unique<gpu::Backend>();
}
}  // namespace sora::hal
