// Test 3: Scene IR. A transform-only delta must move no vertex data and rebuild no BLAS, and the
// incrementally updated backend must render exactly what a fresh one does. A camera-only delta must
// not even rebuild the TLAS, unless a commit in between was never uploaded. The camera track has no end.
#include <algorithm>
#include <cmath>
#include <thread>

#include "test_util.hpp"

using namespace sora;
using scene::DirtyBits;

namespace {

void session_rules() {
    scene::SceneSession session;
    const auto mesh = session.reserve_mesh();
    const auto material = session.reserve_material();
    const auto instance = session.reserve_instance();
    session.commit(scene::SceneDelta()
                       .set_mesh(mesh, scene::make_quad())
                       .set_material(material, scene::make_material(vec3(0.5f)))
                       .set_instance(instance, {mesh, material}));
    const auto before = session.current();

    // Invalid deltas are rejected as a whole.
    CHECK(test::throws([&] {
        session.commit(scene::SceneDelta().set_visible(instance, false).set_transform({99, 1}, {}));
    }));
    CHECK(test::throws([&] { session.commit(scene::SceneDelta().remove_mesh(mesh)); }));  // still in use
    CHECK(test::throws([&] { session.commit(scene::SceneDelta().set_points(mesh, {{0, 0, 0}})); }));
    CHECK(session.current().state == before.state && session.current().revision == before.revision);

    CHECK(session.commit(scene::SceneDelta().set_visible(instance, false)).dirty == DirtyBits::Visibility);
    CHECK(before.state->instances[instance.index].value->visible);  // snapshots are immutable

    session.commit(scene::SceneDelta().remove_instance(instance));
    CHECK(test::throws([&] { session.commit(scene::SceneDelta().set_visible(instance, true)); }));  // stale
}

void worlds_are_compared_by_content() {
    auto program = scene::make_builtin_scene("moving_shadow");
    auto& session = program.session;
    const auto before = session.current().state;
    scene::Camera camera = before->camera;
    camera.position.x += 1;
    CHECK(same_world(*before, *session.commit(scene::SceneDelta().set_camera(camera)).state));
    CHECK(!same_world(*before, *session.commit(program.evaluate(0.25f)).state));
    CHECK(same_world(*before, *session.commit(program.evaluate(0.0f)).state));  // moved there and back
    CHECK(!same_world(*before, *session.commit(scene::SceneDelta().set_environment(vec3(0.5f))).state));
}

void lights_are_compared_by_themselves() {
    auto program = scene::make_builtin_scene("moving_shadow");
    auto& session = program.session;
    const auto before = session.current().state;
    CHECK(same_lighting(*before, *session.commit(program.evaluate(0.25f)).state));  // moves things that do not shine
    std::uint32_t slot = 0;
    while (is_black(before->materials[before->instances[slot].value->material.index].value->emission)) ++slot;
    const scene::Handle<scene::Instance> light{slot, before->instances[slot].generation};
    const auto material = before->instances[slot].value->material;
    const auto transform = before->instances[slot].value->transform;
    const auto shines_alike = [&](const scene::SceneDelta& there, const scene::SceneDelta& back) {
        const bool alike = same_lighting(*before, *session.commit(there).state);
        CHECK(same_lighting(*before, *session.commit(back).state));
        return alike;
    };
    using Delta = scene::SceneDelta;
    CHECK(!shines_alike(Delta().set_environment(vec3(0.5f)), Delta().set_environment(before->environment)));
    CHECK(!shines_alike(Delta().set_visible(light, false), Delta().set_visible(light, true)));
    CHECK(!shines_alike(Delta().set_transform(light, scene::still(scene::translation({0, 5, 0}))),
                        Delta().set_transform(light, transform)));
    CHECK(!shines_alike(Delta().set_material(material, scene::make_emitter(vec3(1.0f))),
                        Delta().set_material(material, *before->materials[material.index].value)));

    scene::MaterialDesc faded = *before->materials[material.index].value;
    faded.opacity = 0.5f;
    CHECK(!shines_alike(Delta().set_material(material, faded), Delta().set_material(material, *before->materials[material.index].value)));

    // Another image on the lamp is another light. On anything else it is not.
    const auto first = session.reserve_texture(), second = session.reserve_texture();
    const auto gray = [](float v) { return scene::TextureDesc{1, 1, {v, v, v, 1}, {}}; };
    scene::MaterialDesc screen = *before->materials[material.index].value, wall = scene::make_material(vec3(0.5f));
    screen.emission_tex = first.index;
    wall.base_color_tex = second.index;
    const auto paint = session.reserve_material();
    const auto lit = session.commit(Delta().set_texture(first, gray(0.2f)).set_texture(second, gray(0.2f))
                                        .set_material(material, screen).set_material(paint, wall)).state;
    CHECK(!same_lighting(*before, *lit));
    CHECK(same_lighting(*lit, *session.commit(Delta().set_texture(second, gray(0.7f))).state));
    CHECK(!same_lighting(*lit, *session.commit(Delta().set_texture(first, gray(0.7f))).state));
    screen.emission_tex = second.index;
    CHECK(!same_lighting(*lit, *session.commit(Delta().set_material(material, screen)).state));
}

// The camera turns round at both ends of the track, without a stop and without a jump.
void track_goes_back_and_forth() {
    const scene::Camera base = scene::make_builtin_scene("multilight").session.current().state->camera;
    const auto position = [&](std::uint32_t frame) { return scene::track_camera(base, frame).position; };
    const auto target = [&](std::uint32_t frame) { return scene::track_camera(base, frame).target; };
    constexpr std::uint32_t kLast = scene::kTrackFrames - 1, kPeriod = 2 * kLast;
    const float step = length(position(1) - position(0));
    CHECK(step > 0);
    for (std::uint32_t k = 0; k < 3 * kPeriod; ++k) {
        CHECK(std::abs(length(position(k + 1) - position(k)) - step) < 1e-4f);
        const std::uint32_t phase = k % kPeriod, same = phase <= kLast ? phase : kPeriod - phase;
        CHECK(length(position(k) - position(same)) == 0 && length(target(k) - target(same)) == 0);
    }
    CHECK(std::abs(length(position(kLast) - position(0)) - step * kLast) < 1e-4f);
}

double difference(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    double d = 0;
    for (std::size_t i = 0; i < a.linear.size(); ++i) d += length(a.linear[i] - b.linear[i]);
    return d / static_cast<double>(a.linear.size());
}

void backend_sync(const char* name) {
    auto program = scene::make_builtin_scene("moving_shadow");
    auto& session = program.session;
    auto backend = hal::make_backend(name);
    hal::RenderConfig config;
    config.width = 64;
    config.height = 36;
    config.spp = 4;
    hal::RenderOutput before, after, fresh;

    const auto initial = backend->upload_snapshot(session.current());
    backend->render(config, before);
    CHECK(initial.vertex_upload_bytes > 0 && initial.vertex_reupload_bytes == 0 && initial.blas_builds == 2);

    const auto snapshot = session.commit(program.evaluate(0.25f));
    CHECK(snapshot.dirty == DirtyBits::Transform);
    const auto moved = backend->upload_snapshot(snapshot);
    std::printf("%-5s transform-only: reupload %llu bytes, upload %llu bytes, %u BLAS, %u TLAS\n", name,
                static_cast<unsigned long long>(moved.vertex_reupload_bytes),
                static_cast<unsigned long long>(moved.vertex_upload_bytes), moved.blas_builds, moved.tlas_builds);
    CHECK(moved.vertex_reupload_bytes == 0 && moved.vertex_upload_bytes == 0 && moved.index_bytes == 0);
    CHECK(moved.blas_builds == 0 && moved.tlas_builds == 1);

    backend->render(config, after);
    auto other = hal::make_backend(name);
    other->upload_snapshot(snapshot);
    other->render(config, fresh);
    CHECK(difference(after, before) > 1e-3);  // the edit is visible
    CHECK(difference(after, fresh) < 1e-6);

    // Control: editing points does transfer exactly that mesh and rebuilds one BLAS.
    auto points = scene::make_quad().positions;
    for (Vec3& p : points) p.y += 0.01f;
    const auto edited = session.commit(scene::SceneDelta().set_points({0, 1}, points));
    CHECK(edited.dirty == DirtyBits::Points);
    const auto resent = backend->upload_snapshot(edited);
    std::printf("%-5s points edit:    reupload %llu bytes, %u BLAS\n", name,
                static_cast<unsigned long long>(resent.vertex_reupload_bytes), resent.blas_builds);
    CHECK(resent.vertex_reupload_bytes == points.size() * sizeof(Vec3));
    CHECK(resent.index_bytes == 0 && resent.blas_builds == 1);

    // Hiding everything leaves an empty, still renderable scene.
    scene::SceneDelta hide;
    for (std::uint32_t i = 0; i < edited.state->instances.size(); ++i) hide.set_visible({i, 1}, false);
    hide.set_environment(vec3(0.25f));
    backend->upload_snapshot(session.commit(hide));
    backend->render(config, after);
    CHECK(std::abs(after.stats.mean_luminance - 0.25) < 1e-5);
}

// Uploads only the last of `commits`, then checks the TLAS work and the image against a fresh backend.
void check_upload(const char* name, const char* what, const std::vector<scene::SceneDelta>& commits,
                  std::uint32_t tlas_builds) {
    auto program = scene::make_builtin_scene("moving_shadow");
    auto& session = program.session;
    hal::RenderConfig config;
    config.width = 64;
    config.height = 36;
    config.spp = 4;
    hal::RenderOutput before, after, expected;
    auto backend = hal::make_backend(name);
    backend->upload_snapshot(session.current());
    backend->render(config, before);

    for (const auto& delta : commits) session.commit(delta);
    const auto stats = backend->upload_snapshot(session.current());
    backend->render(config, after);
    std::printf("%-5s %s: %u TLAS\n", name, what, stats.tlas_builds);
    CHECK(stats.tlas_builds == tlas_builds && stats.blas_builds == 0);
    CHECK(stats.vertex_upload_bytes == 0 && stats.vertex_reupload_bytes == 0);

    auto fresh = hal::make_backend(name);
    CHECK(fresh->upload_snapshot(session.current()).tlas_builds == 1);
    fresh->render(config, expected);
    CHECK(difference(after, before) > 1e-3);
    CHECK(difference(after, expected) < 1e-6);
}

void view_only_updates(const char* name) {
    auto program = scene::make_builtin_scene("moving_shadow");
    auto camera = program.session.current().state->camera;
    camera.position.x += 0.5f;
    const auto view = scene::SceneDelta().set_camera(camera);
    const auto view_and_sky = scene::SceneDelta().set_camera(camera).set_environment(vec3(0.5f));
    const auto move = program.evaluate(0.25f);
    check_upload(name, "camera only", {view}, 0);
    check_upload(name, "camera and environment", {view_and_sky}, 0);
    check_upload(name, "unseen transform, then camera", {move, view}, 1);
    check_upload(name, "unseen camera, then transform", {view, move}, 1);

    // A clean commit of another session is not a view change, even with the next revision number.
    auto backend = hal::make_backend(name);
    backend->upload_snapshot(program.session.current());
    auto other = scene::make_builtin_scene("moving_shadow");
    const auto foreign = other.session.commit(view);
    CHECK(foreign.revision == program.session.current().revision + 1 && foreign.dirty == DirtyBits::None);
    CHECK(backend->upload_snapshot(foreign).tlas_builds == 1);
    CHECK(backend->upload_snapshot(foreign).tlas_builds == 0);  // the very same state again
}

// Two sessions that name their only mesh alike. A worker that stays alive and renders one after the other
// must not mistake the second mesh for the first, neither its topology nor its points.
void sessions_do_not_share_meshes(const char* name) {
    const auto build = [](const scene::Mesh& mesh) {
        scene::SceneSession session;
        const auto m = session.reserve_mesh();
        const auto material = session.reserve_material();
        session.commit(scene::SceneDelta()
                           .set_mesh(m, mesh)
                           .set_material(material, scene::make_emitter(vec3(1.0f)))
                           .set_instance(session.reserve_instance(), {m, material, scene::still(scene::identity())})
                           .set_camera({{1, 2, 3}, {0, 0, 0}, {0, 1, 0}, 40}));
        return session.current();
    };
    scene::Mesh raised = scene::make_box();
    for (Vec3& p : raised.positions) p.y += 0.4f;
    const auto box = build(scene::make_box()), ball = build(scene::make_sphere(2)), other_box = build(raised);
    const auto version = [](const scene::Snapshot& s) { return s.state->meshes[0].value->topology_version; };
    CHECK(version(box) != version(ball) && version(ball) != version(other_box) && version(box) != version(other_box));

    hal::RenderConfig config;
    config.width = 64;
    config.height = 36;
    config.spp = 1;
    hal::RenderOutput image, expected, previous;
    auto worker = hal::make_backend(name);
    for (const auto& snapshot : {box, ball, other_box, box}) {
        CHECK(worker->upload_snapshot(snapshot).blas_builds == 1);
        worker->render(config, image);
        auto fresh = hal::make_backend(name);
        fresh->upload_snapshot(snapshot);
        fresh->render(config, expected);
        CHECK(difference(image, expected) == 0);
        if (!previous.linear.empty()) CHECK(difference(image, previous) > 1e-3);
        previous = image;
    }

    // Sessions on different threads draw from the same numbers.
    std::vector<std::uint64_t> versions(64);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            for (std::size_t i = t; i < versions.size(); i += 8) versions[i] = version(build(scene::make_quad()));
        });
    for (auto& thread : threads) thread.join();
    std::sort(versions.begin(), versions.end());
    CHECK(std::adjacent_find(versions.begin(), versions.end()) == versions.end());
}

}  // namespace

int main() {
    session_rules();
    worlds_are_compared_by_content();
    lights_are_compared_by_themselves();
    track_goes_back_and_forth();
    sessions_do_not_share_meshes("cpu");
    sessions_do_not_share_meshes("metal");
    view_only_updates("cpu");
    view_only_updates("metal");
    backend_sync("cpu");
    backend_sync("metal");
    return test::finish();
}
