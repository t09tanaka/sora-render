// Test 3: Scene IR. A transform-only delta must move no vertex data and rebuild no BLAS, and the
// incrementally updated backend must render exactly what a fresh one does. A camera-only delta must
// not even rebuild the TLAS, unless a commit in between was never uploaded.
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

}  // namespace

int main() {
    session_rules();
    view_only_updates("cpu");
    view_only_updates("metal");
    backend_sync("cpu");
    backend_sync("metal");
    return test::finish();
}
