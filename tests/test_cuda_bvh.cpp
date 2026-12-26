#include "hal/cuda/cuda_bvh.hpp"
#include "test_util.hpp"

using namespace sora;
using namespace sora::hal::gpu;

int main() {
    using namespace scene;
    CHECK(closest({}, {}, {0, 0, 1}, 100, 0).instance == kNoHit);
    SceneSession session;
    const auto mesh = session.reserve_mesh();
    const auto material = session.reserve_material();
    Mesh triangles;
    for (int i = 0; i < 32; ++i) {
        const u32 base = 3 * i;
        const float x = float(i * 4);
        triangles.positions.insert(triangles.positions.end(), {{x, 0, 0}, {x + 1, 0, 0}, {x, 1, 0}});
        triangles.indices.insert(triangles.indices.end(), {base, base + 1, base + 2});
    }
    const MotionTransform motion{identity(), translation({2, 0, 2}) * scaling({2, 1, 2})};
    const auto snapshot = session.commit(SceneDelta()
        .set_mesh(mesh, triangles).set_material(material, make_material(vec3(1)))
        .set_instance(session.reserve_instance(), {mesh, material, still(translation({0, 0, -2}))})
        .set_instance(session.reserve_instance(), {mesh, material, motion})
        .set_instance(session.reserve_instance(), {mesh, material, still(translation({0, 0, 3})), false}));
    const auto list = build_draw_list(*snapshot.state);
    const auto top = build_tlas(*snapshot.state, list), bottom = build_blas(triangles);
    CHECK(top.size() == 3 && bottom.size() == 63);
    MeshView view{bottom.data(), triangles.positions.data(), nullptr, triangles.indices.data()};
    World w{top.data(), &view, list.instances.data(), nullptr, nullptr};
    const Vec3 down{0, 0, -1};
    for (float time : {0.f, 0.25f, 0.5f, 0.999f}) {
        for (u32 p = 0; p < 32; ++p) {
            Vec3 eye = transform_point(lerp(motion.open, motion.close, time), {4 * p + 0.25f, 0.25f, 0});
            eye.z = 5;
            const auto hit = closest(w, eye, down, 10, time);
            CHECK(hit.instance == 1 && hit.primitive == p);
            CHECK(std::abs(hit.distance - (5 - 2 * time)) < 1e-5f);
            CHECK(std::abs(hit.b1 - 0.25f) < 3e-5f && std::abs(hit.b2 - 0.25f) < 1e-5f);
            CHECK(closest(w, eye, down, hit.distance, time, true).instance == kNoHit);
            CHECK(closest(w, eye, down, hit.distance + 0.01f, time, true).instance != kNoHit);
        }
    }
    CHECK(closest(w, {0, 0, 5}, down, 10, 0.5f).instance == 0);
    CHECK(closest(w, {0.9f, 0.9f, 5}, down, 10, 0).instance == kNoHit);
    CHECK(closest(w, {0, 0, 5}, {1, 0, 0}, 10, 0).instance == kNoHit);

    // Directions with a component so small that its reciprocal is infinite, from exactly on the edge of a box inwards.
    for (float tiny : {0.0f, 1e-45f, 1e-39f, 1e-38f, 1.2e-38f}) {
        CHECK(closest(w, {0.0f, 0.25f, 5}, {tiny, 0, -1}, 10, 0).primitive == 0);
        CHECK(closest(w, {0.0f, 0.25f, 5}, {tiny, tiny, -1}, 10, 0).instance == 1);
        CHECK(closest(w, {0.25f, 0.0f, 5}, {0, tiny, -1}, 10, 0).instance == 1);
        CHECK(closest(w, {-0.5f, 0.25f, 5}, {tiny, 0, -1}, 10, 0).instance == kNoHit);
    }
    return test::finish();
}
