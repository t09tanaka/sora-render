// Porting parity: with identical seeds Metal and Layer A trace the same paths, so images agree
// pixel by pixel. Also covers batch splitting and general (rotating, scaling) motion.
#include "test_util.hpp"

using namespace sora;

namespace {

double relative_l1(const test::Image& a, const test::Image& b) {
    double difference = 0, total = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        difference += std::abs(a[i] - b[i]);
        total += b[i];
    }
    return difference / total;
}

test::Image render(hal::RenderBackend& backend, const hal::RenderConfig& config, std::uint32_t* waves = nullptr) {
    hal::RenderOutput out;
    backend.render(config, out);
    CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
    if (waves) *waves = out.stats.waves;
    return test::to_image(out);
}

// A flattened sphere that turns, stretches and moves within the shutter interval.
scene::Snapshot tumbling() {
    auto program = scene::make_builtin_scene("cornell");
    auto& session = program.session;
    const auto mesh = session.reserve_mesh();
    const auto material = session.reserve_material();
    const auto instance = session.reserve_instance();
    using namespace scene;
    const MotionTransform motion{translation({0, 1.0f, 0.3f}) * rotation_x(0.2f) * scaling({0.3f, 0.1f, 0.2f}),
                                 translation({0.3f, 1.3f, 0.3f}) * rotation_x(1.1f) * scaling({0.2f, 0.2f, 0.4f})};
    return session.commit(SceneDelta()
                              .set_mesh(mesh, make_sphere(3))
                              .set_material(material, make_material({0.7f, 0.7f, 0.2f}, 0.4f))
                              .set_instance(instance, {mesh, material, motion, true}));
}

}  // namespace

int main() {
#if defined(SORA_HAS_METAL)
    auto gpu = hal::make_metal_backend();
#else
    auto gpu = hal::make_cuda_backend();
#endif
    auto cpu = hal::make_cpu_backend();
    hal::RenderConfig config;
    config.width = 80;
    config.height = 45;
    config.spp = 16;

    for (std::string name : {"cornell", "multilight", "moving_shadow", "tumbling"}) {
        const auto snapshot = name == "tumbling" ? tumbling() : scene::make_builtin_scene(name).session.current();
        gpu->upload_snapshot(snapshot);
        cpu->upload_snapshot(snapshot);
        for (std::uint32_t sampler : {kSamplerSobol, kSamplerPcg, kSamplerBlueNoise}) {
            config.sampler = sampler;
            const double error = relative_l1(render(*gpu, config), render(*cpu, config));
            const char* label = sampler == kSamplerSobol ? "sobol" : sampler == kSamplerPcg ? "pcg" : "blue-noise";
            std::printf("%-14s %-10s relative L1 %.2e\n", name.c_str(), label, error);
            CHECK(error < 0.01);
        }
    }

    // Splitting the frame into many small batches (tiles and sample ranges) changes nothing.
    for (hal::RenderBackend* backend : {gpu.get(), cpu.get()})
        for (std::uint32_t sampler : {kSamplerSobol, kSamplerBlueNoise}) {
            config.sampler = sampler;
            std::uint32_t waves = 0;
            const auto whole = render(*backend, config, &waves);
            CHECK(waves == 1);
            for (std::uint32_t capacity : {1000u, 10000u}) {
                hal::RenderConfig split = config;
                split.max_wave_rays = capacity;
                const double error = relative_l1(render(*backend, split, &waves), whole);
                std::printf("%s split into %u waves: relative L1 %.2e\n", backend->name(), waves, error);
                CHECK(waves > 1);
                CHECK(error < 1e-5);
            }
        }
    return test::finish();
}
