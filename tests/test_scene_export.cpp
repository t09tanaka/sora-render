// Scene export: what it refuses, and that signed zeros do not count as motion.
#include <limits>

#include "test_util.hpp"

using namespace sora;

namespace {

std::string export_with(const scene::Camera& camera, const scene::SceneState& state) {
    return io::scene_json("cornell", state, hal::RenderConfig{}, {camera});
}

void cameras() {
    const auto program = scene::make_builtin_scene("cornell");
    const auto& state = *program.session.current().state;
    const auto rejects = [&](auto edit) {
        scene::Camera camera = state.camera;
        edit(camera);
        return test::throws([&] { export_with(camera, state); });
    };
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();
    CHECK(!rejects([](scene::Camera&) {}));
    CHECK(!rejects([](scene::Camera& c) { c.up = vec3(0, 100, 0); }));
    CHECK(rejects([](scene::Camera& c) { c.target = c.position; }));
    CHECK(rejects([](scene::Camera& c) { c.up = c.target - c.position; }));
    CHECK(rejects([](scene::Camera& c) { c.up = (c.position - c.target) * 3.0f; }));
    CHECK(rejects([](scene::Camera& c) { c.up = vec3(0.0f); }));
    CHECK(rejects([](scene::Camera& c) { c.position.x = kNan; }));
    CHECK(rejects([](scene::Camera& c) { c.target.y = kInf; }));
    CHECK(rejects([](scene::Camera& c) { c.vfov_deg = 0.0f; }));
    CHECK(rejects([](scene::Camera& c) { c.vfov_deg = kNan; }));
}

void values() {
    auto program = scene::make_builtin_scene("cornell");
    auto& session = program.session;
    const auto camera = session.current().state->camera;

    auto open = scene::identity(), close = scene::identity();
    open.c0.y = -0.0f;
    CHECK(open == close);
    session.commit(scene::SceneDelta().set_transform({0, 1}, {open, close}));
    CHECK(!test::throws([&] { export_with(camera, *session.current().state); }));
    close.t.x = 0.1f;
    session.commit(scene::SceneDelta().set_transform({0, 1}, {open, close}));
    CHECK(test::throws([&] { export_with(camera, *session.current().state); }));  // moving

    // The scene itself takes no such number, but the exporter must not write one either.
    scene::SceneState state = *session.commit(scene::SceneDelta().set_transform({0, 1}, scene::still(open))).state;
    CHECK(!test::throws([&] { export_with(camera, state); }));
    state.environment = vec3(std::numeric_limits<float>::infinity());
    CHECK(test::throws([&] { export_with(camera, state); }));
}

}  // namespace

int main() {
    cameras();
    values();
    return test::finish();
}
