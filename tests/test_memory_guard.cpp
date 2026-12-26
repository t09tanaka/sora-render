// Verifies that the Metal backend rejects huge GPU buffer requests before allocating wired memory.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/builtin_scenes.hpp"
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

}  // namespace

int main() {
    fast_mode_huge_spp_rejected_before_allocation();
    env_budget_override_blocks_oversized_render();
    return test::finish();
}
