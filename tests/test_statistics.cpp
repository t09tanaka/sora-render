// Test 2: two-layer statistical agreement on a low-resolution Cornell box, 256 spp per backend.
#include "test_util.hpp"

using namespace sora;

int main() {
    constexpr int kSize = 64, kReplicates = 16;
    auto program = scene::make_builtin_scene("cornell");
    // The scene is framed for 16:9; widen the view so that a square image includes the side walls.
    scene::Camera camera = program.session.current().state->camera;
    camera.vfov_deg = 62.0f;
    const auto snapshot = program.session.commit(scene::SceneDelta().set_camera(camera));

    hal::RenderConfig config;
    config.width = config.height = kSize;
    config.spp = 16;
    auto metal_backend = hal::make_metal_backend();
    metal_backend->upload_snapshot(snapshot);
    auto cpu_backend = hal::make_cpu_backend();
    cpu_backend->upload_snapshot(snapshot);

    // Disjoint seeds: the estimates being compared are independent.
    const auto metal = test::replicate_backend(*metal_backend, config, kReplicates, 100);
    const auto cpu = test::replicate_backend(*cpu_backend, config, kReplicates, 200);
    oracle::Settings settings;
    settings.width = settings.height = kSize;
    settings.samples_per_pixel = 128;  // naive sampling is noisier, so it gets more samples
    settings.max_bounces = static_cast<int>(config.max_bounces);
    const auto reference = test::replicate_oracle(test::to_oracle(*snapshot.state), settings, kReplicates);

    test::compare("metal vs layer A (shared headers, CPU)", kSize, kSize, metal, cpu);
    test::compare("metal vs layer B (independent oracle)", kSize, kSize, metal, reference);
    test::compare("layer A vs layer B", kSize, kSize, cpu, reference);
    config.sampler = kSamplerBlueNoise;
    test::compare("metal with blue noise vs with sobol", kSize, kSize,
                  test::replicate_backend(*metal_backend, config, kReplicates, 300), metal);
    return test::finish();
}
