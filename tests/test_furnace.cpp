// Test 1: white furnace. Metal, Layer A and Layer B must all return 1.0 +- 0.5 %.
#include "test_util.hpp"

using namespace sora;

namespace {

constexpr int kSize = 64, kSpp = 64;

void check_image(const char* label, const test::Image& image) {
    const double mean = test::region_mean(kSize, 0, kSize, 0, kSize, 3)(image);
    double lowest = INFINITY, highest = -INFINITY;
    for (double v : image) {
        lowest = std::min(lowest, v);
        highest = std::max(highest, v);
    }
    std::printf("%-27s mean %.6f  error %.4f%%  pixels [%.4f, %.4f]\n", label, mean, 100 * std::abs(mean - 1), lowest,
                highest);
    CHECK(std::abs(mean - 1.0) <= 0.005);
}

// A closed box whose walls emit 0.5 and reflect 0.5 has radiance 0.5 / (1 - 0.5) = 1 in every
// direction. Unlike the convex furnace this exercises NEE, MIS weights and Russian roulette, and
// its unequal walls make the light-picking distribution non-uniform.
scene::Program enclosure() {
    scene::Program p;
    scene::Mesh box = scene::make_box();
    for (std::size_t i = 0; i < box.indices.size(); i += 3) std::swap(box.indices[i + 1], box.indices[i + 2]);
    auto material = scene::make_material(vec3(0.5f), 1.0f, 0.0f, 0.0f);
    material.emission = vec3(0.5f);
    const auto mesh = p.session.reserve_mesh();
    const auto mat = p.session.reserve_material();
    const auto instance = p.session.reserve_instance();
    p.session.commit(scene::SceneDelta()
                         .set_mesh(mesh, box)
                         .set_material(mat, material)
                         .set_instance(instance, {mesh, mat, scene::still(scene::scaling({2.0f, 1.0f, 3.0f})), true})
                         .set_camera({{0.3f, 0.2f, 0.7f}, {-0.4f, -0.3f, -1.0f}, {0, 1, 0}, 70.0f}));
    return p;
}

void check_scene(const std::string& label, const scene::Snapshot& snapshot, std::uint32_t max_bounces) {
    hal::RenderConfig config;
    config.width = config.height = kSize;
    config.spp = kSpp;
    config.max_bounces = max_bounces;
    for (const char* name : {"metal", "cpu"}) {
        auto backend = hal::make_backend(name);
        backend->upload_snapshot(snapshot);
        for (const bool adaptive : {false, true}) {
            config.adaptive = adaptive;
            config.adaptive_threshold = 0.004f;
            hal::RenderOutput out;
            backend->render(config, out);
            CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0);
            check_image((label + " " + name + (adaptive ? " adaptive" : "")).c_str(), test::to_image(out));
            if (adaptive)
                std::printf("  at %.2f samples per pixel\n", static_cast<double>(out.stats.samples) / (kSize * kSize));
        }
    }
    oracle::Settings settings;
    settings.width = settings.height = kSize;
    settings.samples_per_pixel = kSpp;
    settings.max_bounces = static_cast<int>(max_bounces);
    check_image((label + " oracle").c_str(), oracle::render(test::to_oracle(*snapshot.state), settings));
}

}  // namespace

int main() {
    check_scene("furnace", scene::make_builtin_scene("furnace").session.current(), 8);
    check_scene("enclosure", enclosure().session.current(), 24);
    return test::finish();
}
