// Test 4: every ray of a path sees the world at time[path_id].
#include "test_util.hpp"

using namespace sora;

namespace {

constexpr std::uint32_t kLight = 1, kCanopy = 2;  // instance slots in moving_shadow
constexpr std::uint32_t kLightMaterial = 3;

struct Channels {
    double red, green;
};
Channels mean(const hal::RenderOutput& out) {
    Channels c{0, 0};
    for (Vec3 v : out.linear) {
        c.red += v.x / static_cast<double>(out.linear.size());
        c.green += v.y / static_cast<double>(out.linear.size());
    }
    return c;
}

void check_backend(const char* name) {
    auto backend = hal::make_backend(name);
    auto program = scene::make_builtin_scene("moving_shadow");
    auto& session = program.session;
    hal::RenderConfig config;
    config.width = 96;
    config.height = 54;
    config.spp = 64;
    config.max_bounces = 1;
    const auto render = [&](const scene::Snapshot& snapshot) {
        backend->upload_snapshot(snapshot);
        hal::RenderOutput out;
        backend->render(config, out);
        CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0);
        CHECK(out.stats.shadow_rays > 0 && out.stats.time_mismatch_count == 0);
        return mean(out);
    };

    // Only the panel reflects red and it always moves inside the canopy's umbra. With direct
    // lighting only, any red at all means a shadow ray was traced at a foreign time.
    const auto with = render(session.current());
    // Control: without the canopy the panel is lit, so it is in view and would show the error.
    const auto without = render(session.commit(scene::SceneDelta().set_visible({kCanopy, 1}, false)));
    std::printf("%-5s panel red: %.3g under the canopy, %.3g without it\n", name, with.red, without.red);
    CHECK(with.red == 0.0);
    CHECK(without.red > 1e-3);

    // A floor point crossed by the shadow. Seen from the light's centre at height 6, the canopy
    // edge (half width 0.7, height 1, centre sweeping -0.8 .. 0.8) covers x = 0 while its centre
    // is within 0.7: 87.5 % of the shutter. The penumbra is symmetric and averages out.
    config.width = config.height = 16;
    config.spp = 256;
    const auto close_up = scene::SceneDelta().set_camera({{0, 3.2f, 7.0f}, {0, 0, 0.55f}, {0, 1, 0}, 0.5f});
    session.commit(close_up);
    const double lit = render(session.current()).green;
    const double swept = render(session.commit(scene::SceneDelta().set_visible({kCanopy, 1}, true))).green;
    std::printf("%-5s swept floor: %.4f of the unshadowed value (expected 0.125)\n", name, swept / lit);
    CHECK(std::abs(swept / lit - 0.125) < 0.01);
}

void check_against_oracle() {
    constexpr int kWidth = 64, kHeight = 40, kReplicates = 16;
    // Naive sampling almost never finds the scene's tiny light, so both sides get a larger, dimmer
    // one of the same power.
    auto program = scene::make_builtin_scene("moving_shadow");
    using namespace scene;
    const auto snapshot = program.session.commit(
        SceneDelta()
            .set_material({kLightMaterial, 1}, make_emitter(vec3(5.0f)))
            .set_transform({kLight, 1}, still(translation({0, 6, 0}) * rotation_x(kPi) * scaling({4, 1, 4}))));
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(snapshot);
    hal::RenderConfig config;
    config.width = kWidth;
    config.height = kHeight;
    config.spp = 16;
    config.max_bounces = 2;
    const auto metal = test::replicate_backend(*backend, config, kReplicates, 300);

    oracle::Settings settings;
    settings.width = kWidth;
    settings.height = kHeight;
    settings.samples_per_pixel = 512;
    settings.max_bounces = 2;
    const auto reference = test::replicate_oracle(test::to_oracle(*snapshot.state), settings, kReplicates);
    test::compare("moving_shadow: metal vs layer B", kWidth, kHeight, metal, reference);
}

}  // namespace

int main() {
    check_backend("cpu");
    check_backend("metal");
    check_against_oracle();
    return test::finish();
}
