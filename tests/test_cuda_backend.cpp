#include "test_util.hpp"

using namespace sora;

namespace {

void check_frame(const hal::RenderOutput& out, const hal::RenderConfig& c) {
    const auto& s = out.stats;
    const auto minimum = std::uint64_t{c.width} * c.height * c.spp;
    if (c.mode == hal::RenderMode::kFast && c.denoise) CHECK(s.samples >= minimum);
    else CHECK(s.samples == minimum);
    CHECK(s.path_rays >= s.samples && s.shadow_rays > 0);
    CHECK(s.nan_count == 0 && s.inf_count == 0 && s.time_mismatch_count == 0);
    CHECK(s.trace_ms > 0 && s.peak_gpu_bytes > 0);
    if (c.hidden) {
        CHECK(out.linear.empty() && out.rgba8.empty());
    } else {
        CHECK(out.linear.size() == c.width * c.height && out.rgba8.size() == 4 * out.linear.size());
        CHECK(s.mean_luminance > 0 && s.post_ms > 0);
    }
}

}  // namespace

int main() {
    auto gpu = hal::make_cuda_backend();
    auto program = scene::make_builtin_scene("moving_shadow");
    auto& session = program.session;
    const auto first = gpu->upload_snapshot(session.current());
    CHECK(first.blas_builds > 0 && first.tlas_builds == 1);
    CHECK(gpu->upload_snapshot(session.current()).tlas_builds == 0);
    hal::RenderConfig c;
    c.width = 64;
    c.height = 36;
    c.max_bounces = 1;
    c.spp = 8;
    c.profile = true;
    c.max_wave_rays = 1000;
    hal::RenderOutput out;
    gpu->render(c, out);
    check_frame(out, c);
    CHECK(out.stats.stage_ms && out.stats.stage_ms->trace > 0 && out.stats.waves > 1);
    for (Vec3 color : out.linear) CHECK(color.x == 0);  // always in the moving canopy's shadow

    const auto update = gpu->upload_snapshot(session.commit(scene::SceneDelta().set_visible({2, 1}, false)));
    CHECK(update.tlas_builds == 1 && update.blas_builds == 0 && update.vertex_reupload_bytes == 0);
    gpu->render(c, out);
    CHECK(std::any_of(out.linear.begin(), out.linear.end(), [](Vec3 v) { return v.x > 0; }));

    const auto cornell = scene::make_builtin_scene("cornell").session.current();
    gpu->upload_snapshot(cornell);
    {
        // The paths of the blue-noise sampler are those of the CPU.
        auto cpu = hal::make_cpu_backend();
        cpu->upload_snapshot(cornell);
        hal::RenderConfig pt = c;
        pt.max_bounces = 4;
        pt.sampler = kSamplerBlueNoise;
        gpu->render(pt, out);
        hal::RenderOutput reference;
        cpu->render(pt, reference);
        const test::Image a = test::to_image(out), b = test::to_image(reference);
        double difference = 0, total = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            difference += std::abs(a[i] - b[i]);
            total += b[i];
        }
        std::printf("blue noise against the CPU: relative L1 %.2e\n", difference / total);
        CHECK(a.size() == b.size() && difference < 0.01 * total);
    }
    gpu->upload_snapshot(scene::make_builtin_scene("multilight").session.current());
    {
        // So are the lamps that the light tree chooses, on both sides of the weights.
        auto cpu = hal::make_cpu_backend();
        cpu->upload_snapshot(scene::make_builtin_scene("multilight").session.current());
        hal::RenderConfig pt = c;
        pt.max_bounces = 4;
        pt.verify = true;
        hal::RenderOutput reference;
        cpu->render(pt, reference);
        const test::Image b = test::to_image(reference);
        const auto apart = [&] {
            gpu->render(pt, out);
            check_frame(out, pt);
            CHECK(out.stats.light_mismatch_count == 0);
            const test::Image a = test::to_image(out);
            double difference = 0, total = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                difference += std::abs(a[i] - b[i]);
                total += b[i];
            }
            return difference / total;
        };
        const double with = apart();
        pt.light_tree = false;
        const double without = apart();
        std::printf("light tree against the CPU: relative L1 %.2e, without it %.2e\n", with, without);
        CHECK(with < 0.01 && without > 0.02);
    }
    gpu->upload_snapshot(cornell);
    for (std::uint32_t spp : {8u, 1u}) {  // even where there would be nothing to choose
        auto adaptive = c;
        adaptive.spp = spp;
        CHECK(!test::throws([&] { gpu->render(adaptive, out); }));
        adaptive.adaptive = true;
        CHECK(test::throws([&] { gpu->render(adaptive, out); }));
        adaptive.adaptive = false;
        adaptive.temporal = true;
        CHECK(test::throws([&] { gpu->render(adaptive, out); }));
    }
    c.mode = hal::RenderMode::kFast;
    c.spp = 1;
    c.hidden = true;
    gpu->render(c, out);
    check_frame(out, c);
    CHECK(out.stats.samples == 4 * c.width * c.height);
    c.hidden = false;
    c.continues = true;
    ++c.seed;
    gpu->render(c, out);
    check_frame(out, c);
    CHECK(out.stats.restir_ms > 0 && out.stats.denoise_ms > 0 && !out.stats.kernel_ms.empty());
    c.denoise = c.restir = false;
    gpu->render(c, out);
    check_frame(out, c);
    CHECK(out.stats.restir_ms == 0 && out.stats.denoise_ms == 0);

    scene::SceneSession empty;
    gpu->upload_snapshot(empty.commit(scene::SceneDelta().set_environment(vec3(0.25f))));
    c.restir = c.denoise = true;
    gpu->render(c, out);
    CHECK(std::abs(out.stats.mean_luminance - 0.25) < 1e-5);
    CHECK(out.stats.shadow_rays == 0);
    return test::finish();
}
