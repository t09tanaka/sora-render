// Verifies that the Metal backend rejects huge GPU buffer requests before allocating wired memory.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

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

}  // namespace

int main() {
    fast_mode_huge_spp_rejected_before_allocation();
    env_budget_override_blocks_oversized_render();
    acceleration_structures_are_checked_before_allocation();
    return test::finish();
}
