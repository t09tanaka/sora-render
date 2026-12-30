// Shadow rays of the path tracer on the GPU: opaque surfaces, those with holes and panes are asked one after the other,
// from surfaces and from fog. The CPU backend, which looks at everything on the way at once, is what they have to agree
// with, path by path.
#include "test_util.hpp"

#include <cstring>
#include <memory>

using namespace sora;
using namespace sora::scene;

namespace {

std::unique_ptr<hal::RenderBackend> metal, cpu;

struct Stage {
    SceneSession session;
    SceneDelta delta;

    Handle<MaterialDesc> add(Mesh m, const MaterialDesc& material, const MotionTransform& at) {
        const auto mesh = session.reserve_mesh();
        delta.set_mesh(mesh, std::move(m));
        const auto handle = session.reserve_material();
        delta.set_material(handle, material);
        delta.set_instance(session.reserve_instance(), {mesh, handle, at, true});
        return handle;
    }
    std::uint32_t texture(TextureDesc t) {
        const auto h = session.reserve_texture();
        delta.set_texture(h, std::move(t));
        return h.index;
    }
    Snapshot commit() { return session.commit(std::exchange(delta, {})); }
};

MaterialDesc matte(float albedo) { return make_material(vec3(albedo), 1.0f, 0.0f, 0.0f); }

hal::RenderConfig settings(std::uint32_t width, std::uint32_t height, std::uint32_t spp, std::uint32_t max_bounces) {
    hal::RenderConfig c;
    c.width = width;
    c.height = height;
    c.spp = spp;
    c.max_bounces = max_bounces;
    return c;
}

hal::RenderOutput render(hal::RenderBackend& backend, const Snapshot& snapshot, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.upload_snapshot(snapshot);
    backend.render(config, out);
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0);
    return out;
}

double relative_l1(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    double difference = 0, total = 0;
    for (std::size_t i = 0; i < a.linear.size(); ++i) {
        const Vec3 d = a.linear[i] - b.linear[i];
        difference += std::abs(d.x) + std::abs(d.y) + std::abs(d.z);
        total += b.linear[i].x + b.linear[i].y + b.linear[i].z;
    }
    return difference / total;
}

bool same_bits(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    return a.linear.size() == b.linear.size() &&
           std::memcmp(a.linear.data(), b.linear.data(), a.linear.size() * sizeof(Vec3)) == 0 &&
           a.stats.shadow_rays == b.stats.shadow_rays;
}

enum Blocker : unsigned { kSolid = 1, kLeaf = 2, kVeil = 4, kPane = 8, kTornPane = 16, kAllBlockers = 31 };
enum Air { kClear, kLampInFog, kSunInFog, kBothInFog };

// A lamp, or the sun, over a floor, and between them whatever is asked for, side by side with some overlap.
Snapshot scene_of(unsigned blockers, Air air, bool moving, bool hidden) {
    Stage s;
    s.add(make_quad(), matte(0.7f), still(scaling({6, 1, 6})));
    if (air != kSunInFog)
        s.add(make_quad(), make_emitter({9, 8, 6}), still(translation({0.2f, 3, 0}) * rotation_x(kPi) * scaling({1, 1, 1})));
    const auto put = [&](Mesh mesh, const MaterialDesc& m, Vec3 at, Vec3 size) {
        const Affine open = translation(at) * scaling(size);
        const auto handle = s.add(std::move(mesh), m, {open, moving ? translation({0.15f, 0.05f, 0}) * open : open});
        if (hidden) s.delta.set_camera_visible(handle, false);
    };
    if (blockers & kSolid) put(make_box(), matte(0.5f), {-0.9f, 1.0f, 0.2f}, {0.5f, 0.1f, 0.5f});
    if (blockers & kLeaf) {
        MaterialDesc leaf = matte(0.6f);
        leaf.alpha_cutoff = 0.5f;
        leaf.base_color_tex = s.texture({2, 2, {1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1}, {}});
        put(make_quad(), leaf, {-0.3f, 1.4f, 0.3f}, {1.0f, 1, 1.0f});
    }
    if (blockers & kVeil) {
        MaterialDesc veil = matte(0.6f);
        veil.opacity = 0.4f;
        put(make_quad(), veil, {0.3f, 1.6f, -0.3f}, {1.2f, 1, 0.8f});
    }
    for (const unsigned kind : {kPane, kTornPane}) {
        if (!(blockers & kind)) continue;
        MaterialDesc pane = make_glass(1.5f, {0.5f, 0.1f, 0.2f});
        pane.thin = 1;
        if (kind == kTornPane) pane.opacity = 0.6f;
        put(make_box(), pane, {0.8f, kind == kPane ? 1.1f : 0.7f, 0.1f}, {0.8f, 0.04f, 0.8f});
    }
    if (air != kClear) {
        FogDesc fog{};
        fog.density = 0.15f;
        fog.height_falloff = 0.3f;
        fog.scatter_albedo = {0.9f, 0.8f, 0.7f};
        fog.anisotropy_g = 0.3f;
        s.delta.set_fog(fog);
    }
    if (air == kSunInFog || air == kBothInFog) s.delta.set_sun({{0.3f, 1, 0.2f}, 0.53f, vec3(20000.0f), true});
    s.delta.set_camera({{0, 1.8f, 5}, {0, 0.8f, 0}, {0, 1, 0}, 45.0f});
    return s.commit();
}

void test_combinations() {
    std::printf("what is in the way\n");
    // Every kind alone, every pair that takes another way through the stages, and all of them.
    for (const unsigned blockers : {0u, +kSolid, +kLeaf, +kVeil, +kPane, +kTornPane, kSolid | kLeaf, kSolid | kPane, kLeaf | kPane,
                                    kVeil | kTornPane, +kAllBlockers})
        for (const Air air : {kClear, kLampInFog, kSunInFog, kBothInFog})
            for (const bool moving : {false, true}) {
                const Snapshot s = scene_of(blockers, air, moving, false);
                const auto config = settings(64, 40, 8, 4);
                const auto gpu = render(*metal, s, config), reference = render(*cpu, s, config);
                const double error = relative_l1(gpu, reference);
                const double rays = double(gpu.stats.shadow_rays) / double(reference.stats.shadow_rays);
                if (error >= 0.004 || std::abs(rays - 1) > 0.002)
                    std::printf("  blockers %u, air %d, moving %d: relative L1 %.2e, %.4f of the shadow rays\n", blockers, air,
                                moving, error, rays);
                CHECK(error < 0.004);
                CHECK(std::abs(rays - 1) <= 0.002);
            }
}

// What the camera does not see throws its shadow all the same, whatever kind it is.
void test_hidden() {
    std::printf("shadows of things that the camera does not see\n");
    for (const unsigned blocker : {kSolid, kLeaf, kVeil, kPane, kTornPane})
        for (const bool moving : {false, true}) {
            const Snapshot s = scene_of(blocker, kLampInFog, moving, true);
            const auto config = settings(64, 40, 8, 1);
            const auto gpu = render(*metal, s, config);
            CHECK(relative_l1(gpu, render(*cpu, s, config)) < 0.004);
            const double darker = relative_l1(gpu, render(*metal, scene_of(0, kLampInFog, moving, true), config));
            std::printf("  blocker %u, moving %d: %.4f\n", blocker, moving, darker);
            CHECK(darker > 0.002);  // there is one
        }
}

// The kernels for scenes that move look for holes in another way. Something far out of sight makes them take it.
void test_static_against_moving() {
    std::printf("the same scene with the kernels for motion\n");
    for (const Air air : {kClear, kBothInFog}) {
        const auto config = settings(64, 40, 16, 4);
        Snapshot images[2];
        for (const bool moving : {false, true}) {
            Stage s;
            s.add(make_quad(), matte(0.7f), still(scaling({6, 1, 6})));
            s.add(make_quad(), make_emitter(vec3(8.0f)), still(translation({0, 3, 0}) * rotation_x(kPi)));
            MaterialDesc veil = matte(0.6f), pane = make_glass(1.5f, {0.5f, 0.1f, 0.2f});
            veil.opacity = 0.4f;
            pane.thin = 1;
            for (int i = 0; i < 4; ++i)
                s.add(make_quad(), veil, still(translation({-0.5f, 0.6f + 0.3f * float(i), 0}) * scaling(vec3(0.9f))));
            s.add(make_box(), pane, still(translation({0.6f, 1, 0}) * scaling({0.8f, 0.05f, 0.8f})));
            s.add(make_box(), matte(0.5f), still(translation({0.4f, 1.6f, 0.4f}) * scaling(vec3(0.2f))));
            const Affine away = translation({0, -500, 0});
            s.add(make_box(), matte(0.5f), {away, moving ? translation({0, -501, 0}) : away});
            if (air != kClear) {
                FogDesc fog{};
                fog.density = 0.1f;
                s.delta.set_fog(fog).set_sun({{0.3f, 1, 0.2f}, 0.53f, vec3(20000.0f), true});
            }
            s.delta.set_camera({{0, 1.8f, 5}, {0, 0.8f, 0}, {0, 1, 0}, 45.0f});
            images[moving] = s.commit();
        }
        const double error = relative_l1(render(*metal, images[1], config), render(*metal, images[0], config));
        std::printf("  relative L1 %.2e\n", error);
        CHECK(error < 0.004);
    }
}

// Something solid right behind a hole, nearer to it than a ray would have to go on to leave the hole behind.
void test_gap() {
    std::printf("solid right behind a hole\n");
    for (const bool moving : {false, true}) {
        Stage s;
        s.add(make_quad(), matte(0.7f), still(scaling({0.5f, 1, 0.5f})));
        s.add(make_quad(), make_emitter(vec3(50.0f)), still(translation({0, 8, 0}) * rotation_x(kPi) * scaling(vec3(0.2f))));
        MaterialDesc nothing = matte(0.5f);
        nothing.opacity = 0.0f;
        const float height = 4.0f, above = std::nextafter(std::nextafter(height, 9.0f), 9.0f);
        s.add(make_quad(), nothing, still(translation({0, height, 0}) * scaling({3, 1, 3})));
        s.add(make_quad(), matte(0.0f), still(translation({0, above, 0}) * scaling({3, 1, 3})));
        const Affine away = translation({0, -500, 0});
        s.add(make_box(), matte(0.5f), {away, moving ? translation({0, -501, 0}) : away});
        s.delta.set_camera({{0, 1, 1}, {0, 0, 0}, {0, 1, 0}, 20.0f});
        for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
            const auto out = render(*backend, s.session.commit(s.delta), settings(32, 32, 16, 1));
            std::printf("  %s, %s: %g\n", backend->name(), moving ? "moving" : "still", out.stats.mean_luminance);
            // No shadow ray gets through. Scattered rays on the GPU still start over behind a hole, and the few that meet
            // the lamp count for next to nothing against its light samples. With shadow rays that did so it was 5e-3.
            CHECK(out.stats.mean_luminance < (backend == metal.get() ? 1e-8 : 1e-30));
        }
    }
}

// Queues are filled in any order, but a path has a single writer at a time, so the bits do not depend on it.
void test_repeats() {
    std::printf("the same bits every time\n");
    for (const bool moving : {false, true}) {
        const Snapshot s = scene_of(kAllBlockers, kBothInFog, moving, false);
        auto config = settings(320, 200, 8, 6);
        const auto first = render(*metal, s, config);
        for (int i = 0; i < 3; ++i) CHECK(same_bits(first, render(*metal, s, config)));
        config.profile = true;  // every stage on its own
        const auto profiled = render(*metal, s, config);
        CHECK(same_bits(first, profiled));
        CHECK(profiled.stats.stage_ms && profiled.stats.stage_ms->fog_shadow > 0 && profiled.stats.stage_ms->shadow > 0);
        config.profile = false;
        config.max_wave_rays = 20000;  // queues that start and end elsewhere
        CHECK(same_bits(first, render(*metal, s, config)));
    }
}

}  // namespace

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    test_combinations();
    test_hidden();
    test_static_against_moving();
    test_gap();
    test_repeats();
    return test::finish();
}
