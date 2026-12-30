// Verifies that the Metal backend rejects huge GPU buffer requests before allocating wired memory.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/builtin_scenes.hpp"
#include "core/scene_builder.hpp"
#include "hal/render_backend.hpp"
#include "test_util.hpp"

namespace {

using namespace sora;

void fast_mode_huge_spp_rejected_before_allocation() {
    auto program = scene::make_builtin_scene("cornell");
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(program.session.commit({}));

    hal::RenderConfig config{};
    config.mode = hal::RenderMode::kFast;
    config.width = 1280;
    config.height = 720;
    config.spp = 256;  // ~41.7 GiB in FastRenderer if unguarded
    config.max_bounces = 4;
    config.seed = 1;

    hal::RenderOutput out;
    bool threw = false;
    std::string message;
    try {
        backend->render(config, out);
    } catch (const std::runtime_error& e) {
        threw = true;
        message = e.what();
    }
    std::printf("huge spp guard: threw=%d msg=%s\n", threw ? 1 : 0, message.c_str());
    CHECK(threw);
    CHECK(message.find("budget") != std::string::npos || message.find("maxBufferLength") != std::string::npos);
}

void env_budget_override_blocks_oversized_render() {
    setenv("SORA_MAX_GPU_MIB", "16", 1);
    auto program = scene::make_builtin_scene("cornell");
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(program.session.commit({}));

    hal::RenderConfig config{};
    config.mode = hal::RenderMode::kFast;
    config.width = 1280;
    config.height = 720;
    config.spp = 1;
    config.max_bounces = 4;
    config.seed = 1;

    hal::RenderOutput out;
    bool threw = false;
    try {
        backend->render(config, out);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    unsetenv("SORA_MAX_GPU_MIB");
    CHECK(threw);
}

// An acceleration structure is larger than what it is built from. It has to be refused before it exists, not when its
// scratch buffer no longer fits beside it.
void acceleration_structures_are_checked_before_allocation() {
    constexpr std::uint32_t kSide = 512;
    scene::Mesh grid;
    for (std::uint32_t y = 0; y <= kSide; ++y)
        for (std::uint32_t x = 0; x <= kSide; ++x)
            grid.positions.push_back({static_cast<float>(x), static_cast<float>((x * 7 + y * 13) % 5), static_cast<float>(y)});
    for (std::uint32_t y = 0; y < kSide; ++y)
        for (std::uint32_t x = 0; x < kSide; ++x) {
            const std::uint32_t a = y * (kSide + 1) + x, b = a + kSide + 1;
            grid.indices.insert(grid.indices.end(), {a, b, b + 1, a, b + 1, a + 1});
        }
    scene::Builder builder;
    builder.instance(builder.mesh(grid), builder.material(scene::make_material(vec3(0.5f))), scene::identity());
    auto program = builder.finish();
    // Room for positions, indices and what the tests before have left behind, but not for the structure.
    setenv("SORA_MAX_GPU_MIB", "64", 1);
    auto backend = hal::make_metal_backend();
    unsetenv("SORA_MAX_GPU_MIB");
    std::string message;
    try {
        backend->upload_snapshot(program.session.current());
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    std::printf("acceleration structure guard: %s\n", message.c_str());
    CHECK(message.find("acceleration structure") != std::string::npos && message.find("budget") != std::string::npos);
}

// The estimate is made of the sizes that are asked for later on, so it has to agree with what is there in the end, and
// with the guard about what is too much.
void estimates_match_what_is_allocated() {
    struct Case {
        const char* scene;
        hal::RenderMode mode;
        std::uint32_t width, height, spp;
        float bloom;
    };
    constexpr auto kPt = hal::RenderMode::kPathTrace, kFast = hal::RenderMode::kFast;
    for (const Case& c : {Case{"cornell", kPt, 640, 360, 3, 0}, Case{"cinema_rain", kPt, 640, 360, 1, 0.2f},
                          Case{"multilight", kFast, 640, 360, 1, 0}, Case{"cinema_rain", kFast, 320, 180, 3, 0}}) {
        auto program = scene::make_builtin_scene(c.scene);
        hal::RenderConfig config{};
        config.mode = c.mode;
        config.width = c.width;
        config.height = c.height;
        config.spp = c.spp;
        config.max_bounces = 2;
        config.look.bloom = c.bloom;
        auto backend = hal::make_metal_backend();
        const auto estimate = backend->estimate_memory(config, *program.session.current().state, {});
        CHECK(estimate && estimate->fits());
        if (!estimate) continue;
        hal::RenderOutput out;
        backend->upload_snapshot(program.session.current());
        backend->render(config, out);
        const double ratio = static_cast<double>(estimate->total()) / static_cast<double>(out.stats.peak_gpu_bytes);
        std::printf("estimate of %s: %.1f MiB, %.3f of the peak\n", c.scene, static_cast<double>(estimate->total()) / 1048576.0, ratio);
        CHECK(ratio > 0.93 && ratio < 1.1);
        CHECK((estimate->fast_state > 0) == (c.mode == kFast) && (estimate->path_state > 0) == (c.mode == kPt));
        CHECK((estimate->textures > 0) == (std::string(c.scene) == "cinema_rain"));
    }
}

// A scene of which little moves has two more acceleration structures at the top, for the path tracing mode only.
void estimates_count_the_structures_of_what_moves() {
    auto backend = hal::make_metal_backend();
    const auto structures = [&](int moving, hal::RenderMode mode) {
        scene::SceneSession session;
        scene::SceneDelta delta;
        const auto mesh = session.reserve_mesh();
        delta.set_mesh(mesh, scene::make_box());
        const auto material = session.reserve_material();
        delta.set_material(material, scene::make_material(vec3(0.5f), 1.0f, 0.0f, 0.0f));
        for (int i = 0; i < 4000; ++i) {
            const Affine open = scene::translation({float(i), 0, 0}), close = scene::translation({float(i), 1, 0});
            delta.set_instance(session.reserve_instance(), {mesh, material, {open, i < moving ? close : open}, true});
        }
        hal::RenderConfig config{};
        config.mode = mode;
        return backend->estimate_memory(config, *session.commit(std::move(delta)).state, {})->acceleration_structures;
    };
    constexpr auto kPt = hal::RenderMode::kPathTrace, kFast = hal::RenderMode::kFast;
    const auto few = structures(1000, kPt), few_fast = structures(1000, kFast), many = structures(1001, kPt);
    std::printf("structures of 4000 boxes: %.2f MiB if 1000 move, %.2f if one more does\n",
                static_cast<double>(few) / 1048576.0, static_cast<double>(many) / 1048576.0);
    CHECK(few_fast == many && structures(1001, kFast) == many);
    CHECK(few > many * 3 / 2 && few < many * 5 / 2);
}

void estimates_tell_what_the_guard_refuses() {
    const char* before = std::getenv("SORA_MAX_GPU_MIB");
    const std::string saved = before ? before : "";
    setenv("SORA_MAX_GPU_MIB", "4096", 1);
    auto program = scene::make_builtin_scene("cornell");
    auto backend = hal::make_metal_backend();
    if (before) setenv("SORA_MAX_GPU_MIB", saved.c_str(), 1);
    else unsetenv("SORA_MAX_GPU_MIB");
    hal::RenderConfig config{};
    config.width = 3840;
    config.height = 2160;
    config.spp = 1;
    CHECK(backend->estimate_memory(config, *program.session.current().state, {})->fits());
    config.mode = hal::RenderMode::kFast;
    const auto estimate = backend->estimate_memory(config, *program.session.current().state, {});
    std::printf("4K in the fast mode: %.0f MiB of %.0f\n", static_cast<double>(estimate->total()) / 1048576.0,
                static_cast<double>(estimate->budget) / 1048576.0);
    CHECK(!estimate->fits());
    backend->upload_snapshot(program.session.current());
    hal::RenderOutput out;
    CHECK(test::throws([&] { backend->render(config, out); }));
}

}  // namespace

int main() {
    // First, because the guards look at everything that the process has allocated.
    estimates_match_what_is_allocated();
    estimates_tell_what_the_guard_refuses();
    fast_mode_huge_spp_rejected_before_allocation();
    env_budget_override_blocks_oversized_render();
    acceleration_structures_are_checked_before_allocation();
    estimates_count_the_structures_of_what_moves();
    return test::finish();
}
