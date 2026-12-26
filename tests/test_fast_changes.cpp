// The fast mode where the benchmark does not look: lights that move, turn, reflect or hide each other, surfaces
// that change, settings that change within a sequence, and settings at their limits.
#include <cstring>

#include "test_util.hpp"

using namespace sora;

namespace {

using scene::operator*;

constexpr std::uint32_t kWidth = 128, kHeight = 72;

hal::RenderConfig settings(hal::RenderMode mode, std::uint32_t spp, std::uint32_t width = kWidth,
                           std::uint32_t height = kHeight) {
    hal::RenderConfig c;
    c.width = width;
    c.height = height;
    c.mode = mode;
    c.spp = spp;
    return c;
}

bool same_image(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    return a.linear.size() == b.linear.size() &&
           std::memcmp(a.linear.data(), b.linear.data(), a.linear.size() * sizeof(Vec3)) == 0;
}

const Affine kDown = scene::rotation_x(kPi), kTowardsEye = scene::rotation_x(kPi / 2);

// A scene of quads and whatever else a test needs.
struct Stage {
    scene::SceneSession session;
    scene::SceneDelta delta;
    scene::Handle<scene::Mesh> quad = session.reserve_mesh();

    Stage() { delta.set_mesh(quad, scene::make_quad()); }
    scene::Handle<scene::Mesh> mesh(scene::Mesh m) {
        const auto h = session.reserve_mesh();
        delta.set_mesh(h, std::move(m));
        return h;
    }
    scene::Handle<scene::MaterialDesc> material(const scene::MaterialDesc& m) {
        const auto h = session.reserve_material();
        delta.set_material(h, m);
        return h;
    }
    scene::Handle<scene::Instance> add(scene::Handle<scene::Mesh> mesh, scene::Handle<scene::MaterialDesc> material,
                                       const scene::MotionTransform& place, bool visible = true) {
        const auto h = session.reserve_instance();
        delta.set_instance(h, {mesh, material, place, visible});
        return h;
    }
    scene::Snapshot commit() { return session.commit(std::exchange(delta, {})); }
};

hal::RenderOutput reference(const scene::Snapshot& snapshot, std::uint32_t spp, std::uint32_t bounces = 8) {
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(snapshot);
    auto config = settings(hal::RenderMode::kPathTrace, spp);
    config.max_bounces = bounces;
    hal::RenderOutput out;
    backend->render(config, out);
    return out;
}

// The last of a few frames of a scene that stays as it is.
hal::RenderOutput fast_image(const scene::Snapshot& snapshot, std::uint32_t bounces = 8, std::uint32_t seed = 1) {
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(snapshot);
    auto config = settings(hal::RenderMode::kFast, 1);
    config.max_bounces = bounces;
    hal::RenderOutput out;
    for (std::uint32_t k = 0; k < 6; ++k) {
        config.seed = seed + k;
        config.continues = k > 0;
        backend->render(config, out);
        CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
    }
    return out;
}

// Compares brightness and single pixels, the latter relative to the brightest one there is. Returns the worst error.
double compare_images(const char* name, const hal::RenderOutput& image, const hal::RenderOutput& expected,
                      double whole_limit, double pixel_limit) {
    double brightest = 0, worst = 0;
    std::size_t at = 0;
    for (Vec3 c : expected.linear) brightest = std::max<double>(brightest, luminance(c));
    for (std::size_t i = 0; i < expected.linear.size(); ++i) {
        const double error = std::abs(luminance(image.linear[i]) - luminance(expected.linear[i])) / brightest;
        if (error > worst) worst = error, at = i;
    }
    const double ratio = image.stats.mean_luminance / expected.stats.mean_luminance;
    std::printf("%-44s brightness %.4f of the reference, worst pixel off by %.3f at (%zu, %zu)\n", name, ratio, worst,
                at % kWidth, at / kWidth);
    CHECK(std::abs(ratio - 1) < whole_limit);
    CHECK(worst < pixel_limit);
    return worst;
}

// A light that slides past while the shutter is open covers most pixels completely for a part of the time.
void moving_lights() {
    for (float speed : {0.2f, 1.5f}) {
        for (bool close : {false, true}) {
            Stage s;
            const Affine shape = kTowardsEye * scene::scaling(close ? vec3(6, 1, 6) : vec3(1.2f, 1, 0.8f));
            s.add(s.quad, s.material(scene::make_emitter({10, 8, 6})),
                  {scene::translation({-speed / 2, 0.1f, 0}) * shape,
                   scene::translation({speed / 2, 0.1f, 0}) * shape});
            s.add(s.quad, s.material(scene::make_material(vec3(0.5f))),
                  scene::still(scene::translation({0, -1, 0}) * scene::scaling({8, 1, 8})));
            s.delta.set_camera({{0, 0.3f, 4}, {0, 0, 0}, {0, 1, 0}, 40.0f});
            const auto snapshot = s.commit();
            const std::string name = std::string(close ? "a light that fills the view" : "a small light") +
                                     ", moving by " + std::to_string(speed).substr(0, 3);
            // Only 32 rays decide about pixels where both the light and what is behind it move past. The worst of 9216
            // pixels is a matter of luck, so this takes the median over three sequences.
            const auto expected = reference(snapshot, 4096);
            std::array<double, 3> worst;
            for (std::uint32_t i = 0; i < 3; ++i)
                worst[i] = compare_images(name.c_str(), fast_image(snapshot, 8, 1 + 100 * i), expected, 0.01, 1.0);
            std::sort(worst.begin(), worst.end());
            CHECK(worst[1] < 0.08);
        }
    }
}

// Lights on whose outline a pixel shows more than the light itself.
void outlines() {
    const scene::Camera camera{{0, 0, 4}, {0, 0, 0}, {0, 1, 0}, 40.0f};
    const auto check = [&](const char* name, Stage& s, double pixel_limit, std::uint32_t bounces = 8) {
        s.delta.set_camera(camera);
        const auto snapshot = s.commit();
        compare_images(name, fast_image(snapshot, bounces), reference(snapshot, 4096, bounces), 0.01, pixel_limit);
    };
    const Affine tilted = scene::rotation_y(0.3f) * kTowardsEye;
    {  // an emitter that also reflects, made of many triangles, next to a lamp
        scene::Mesh grid;
        constexpr std::uint32_t n = 24;
        for (std::uint32_t z = 0; z <= n; ++z)
            for (std::uint32_t x = 0; x <= n; ++x)
                grid.positions.push_back({float(x) / n - 0.5f, 0, float(z) / n - 0.5f});
        for (std::uint32_t z = 0; z < n; ++z)
            for (std::uint32_t x = 0; x < n; ++x) {
                const std::uint32_t a = z * (n + 1) + x, b = a + 1, c = a + n + 1, d = c + 1;
                grid.indices.insert(grid.indices.end(), {a, c, b, b, c, d});
            }
        for (const bool fine : {false, true}) {
            Stage s;
            auto glowing = scene::make_material(vec3(0.9f), 1.0f, 0.0f, 0.0f);
            glowing.emission = vec3(0.5f);
            s.add(fine ? s.mesh(grid) : s.quad, s.material(glowing),
                  scene::still(tilted * scene::scaling({2, 1, 1.6f})));
            s.add(s.quad, s.material(scene::make_emitter(vec3(12))),
                  scene::still(scene::translation({0, 0, 6}) * scene::rotation_x(-kPi / 2) *
                               scene::scaling({2, 1, 2})));
            check(fine ? "a light that reflects, 1152 triangles" : "a light that reflects, 2 triangles", s, 0.06);
        }
    }
    {  // one mesh whose back hides its front
        Stage s;
        scene::Mesh lamp = scene::make_quad();
        for (Vec3 p : scene::make_quad().positions) lamp.positions.push_back({1.3f * p.x, 0.3f, 1.3f * p.z});
        const auto indices = lamp.indices;
        for (std::size_t i = 0; i < indices.size(); i += 3)
            lamp.indices.insert(lamp.indices.end(), {indices[i] + 4, indices[i + 2] + 4, indices[i + 1] + 4});
        s.add(s.mesh(lamp), s.material(scene::make_emitter(vec3(10))), scene::still(tilted));
        s.add(s.quad, s.material(scene::make_emitter(vec3(5))),
              scene::still(scene::translation({1.4f, 0, 0}) * kTowardsEye * scene::scaling({0.3f, 1, 0.3f})));
        check("a lamp seen from behind", s, 0.06);
    }
    {  // something 3 mm in front of a light, 4 m away
        Stage s;
        s.add(s.quad, s.material(scene::make_emitter(vec3(10))), scene::still(tilted));
        s.add(s.quad, s.material(scene::make_material(vec3(0.0f), 1, 0, 0)),
              scene::still(scene::rotation_y(0.3f) * scene::translation({0.5f, 0, 0.003f}) * kTowardsEye));
        check("half a light behind a sheet", s, 0.15);  // the edge of the sheet itself gets 8 rays
    }
    {  // lights in front of each other, of one mesh and of two; slivers, so that pixel centres rarely show them
        scene::Mesh twice = scene::make_quad();
        for (Vec3 p : scene::make_quad().positions) twice.positions.push_back({p.x, -0.2f, p.z});
        const auto indices = twice.indices;
        for (std::uint32_t i : indices) twice.indices.push_back(i + 4);
        Stage one;
        const Affine sliver = kTowardsEye * scene::scaling({2, 1, 0.012f});
        one.add(one.mesh(twice), one.material(scene::make_emitter(vec3(10))), scene::still(sliver));
        check("two slivers of one mesh", one, 0.1);
        Stage two;
        two.add(two.quad, two.material(scene::make_emitter(vec3(10))), scene::still(sliver));
        two.add(two.quad, two.material(scene::make_emitter({2, 4, 10})),
                scene::still(scene::translation({0.3f, 0, -0.2f}) * sliver));
        check("two slivers of two meshes", two, 0.1);
        Stage wall;
        wall.add(wall.quad, wall.material(scene::make_emitter(vec3(10))), scene::still(tilted));
        wall.add(wall.quad, wall.material(scene::make_emitter(vec3(3))),
                 scene::still(scene::translation({0, 0, -1}) * kTowardsEye * scene::scaling({9, 1, 9})));
        check("a light in front of a bright wall", wall, 0.06);
    }
}

// Without the filter every frame is an unbiased estimate of the light, right after a change as well: what could not
// have been chosen in the frame before must not leave a gap.
void changes_leave_no_gap() {
    constexpr int kReplicates = 24;
    struct Event {
        const char* name;
        std::function<scene::SceneDelta(Stage&)> prepare;  // returns the change
    };
    const Affine lamp = scene::translation({0, 2, 0}) * scene::scaling({0.8f, 1, 0.8f}),
                 other = scene::translation({0.6f, 2, 0.2f}) * scene::scaling({0.7f, 1, 0.7f});
    const auto white = [](Stage& s) { return s.material(scene::make_material(vec3(0.8f), 1, 0, 0)); };
    const auto add_floor = [](Stage& s, scene::Handle<scene::MaterialDesc> material) {
        return s.add(s.quad, material, scene::still(scene::scaling({8, 1, 8})));
    };
    const auto add_faint = [](Stage& s) {
        s.add(s.quad, s.material(scene::make_emitter(vec3(1))),
              scene::still(scene::translation({-1, 2, 0}) * kDown * scene::scaling({0.3f, 1, 0.3f})));
    };
    const Event events[] = {
        {"a lamp turns round", [&](Stage& s) {
             add_floor(s, white(s));
             add_faint(s);
             const auto light = s.add(s.quad, s.material(scene::make_emitter(vec3(10))), scene::still(lamp));
             return scene::SceneDelta().set_transform(
                 light, scene::still(scene::translation({0, 2, 0}) * kDown * scene::scaling({0.8f, 1, 0.8f})));
         }},
        {"a black floor is painted", [&](Stage& s) {
             const auto paint = s.material(scene::make_material(vec3(0), 1, 0, 0));
             add_floor(s, paint);
             s.add(s.quad, s.material(scene::make_emitter(vec3(10))), scene::still(lamp * kDown));
             return scene::SceneDelta().set_material(paint, scene::make_material(vec3(0.8f), 1, 0, 0));
         }},
        {"one lamp replaces another", [&](Stage& s) {
             add_floor(s, white(s));
             const auto bright = s.material(scene::make_emitter(vec3(10)));
             const auto up = s.add(s.quad, bright, scene::still(lamp));
             const auto down = s.add(s.quad, bright, scene::still(other * kDown), false);
             return scene::SceneDelta().set_visible(up, false).set_visible(down, true);
         }},
        {"a lamp gets another shape", [&](Stage& s) {
             add_floor(s, white(s));
             add_faint(s);
             const auto mesh = s.mesh(scene::make_quad());
             s.add(mesh, s.material(scene::make_emitter(vec3(10))), scene::still(lamp));
             scene::Mesh turned = scene::make_quad();
             for (std::size_t i = 0; i < turned.indices.size(); i += 3)
                 std::swap(turned.indices[i], turned.indices[i + 1]);
             return scene::SceneDelta().set_mesh(mesh, turned);
         }},
        {"a lamp turns while the shutter is open", [&](Stage& s) {
             add_floor(s, white(s));
             add_faint(s);
             const Affine up = scene::translation({0, 3, 0}) * scene::rotation_x(1.2f),
                          down = up * scene::rotation_x(1.2f);
             s.add(s.quad, s.material(scene::make_emitter(vec3(10))), {up, down});
             return scene::SceneDelta();
         }},
    };
    for (const Event& event : events) {
        Stage s;
        const auto change = event.prepare(s);
        s.delta.set_camera({{0, 1.6f, 0}, {0, 0, 0}, {0, 0, -1}, 36.0f});
        const auto before = s.commit(), now = s.session.commit(change);
        auto plain = hal::make_metal_backend(), fast = hal::make_metal_backend();
        plain->upload_snapshot(now);
        auto config = settings(hal::RenderMode::kPathTrace, 4096, 96, 54);
        config.max_bounces = 1;
        hal::RenderOutput truth;
        plain->render(config, truth);
        // Pixel centres differ from whole pixels by a trace, so the statistics compare the fast mode with itself.
        config.mode = hal::RenderMode::kFast;
        config.denoise = config.restir = false;
        config.spp = 128;
        const auto expected = test::replicate_backend(*plain, config, kReplicates, 1);
        config.restir = true;
        config.spp = 2;
        const auto image = test::replicate(3 * kReplicates, [&](int i) {
            hal::RenderOutput out;
            for (std::uint32_t k = 0; k < 4; ++k) {
                fast->upload_snapshot(k < 3 ? before : now);
                config.seed = 1000 + 10 * static_cast<std::uint32_t>(i) + k;
                config.continues = k > 0;
                fast->render(config, out);
            }
            return test::to_image(out);
        });
        test::compare(event.name, 96, 54, image, expected);
        const double mean = test::estimate(image, test::region_mean(96, 0, 96, 0, 54, 3)).mean;
        CHECK(std::abs(mean / truth.stats.mean_luminance - 1) < 0.002);
    }
}

// Light that has been gathered under other settings must not live on.
void settings_may_change() {
    const auto snapshot = scene::make_builtin_scene("cornell").session.current();
    const auto check = [&](const char* name, const std::function<void(hal::RenderConfig&)>& change) {
        auto used = hal::make_metal_backend(), fresh = hal::make_metal_backend();
        used->upload_snapshot(snapshot);
        fresh->upload_snapshot(snapshot);
        auto config = settings(hal::RenderMode::kFast, 1);
        hal::RenderOutput image, expected;
        for (std::uint32_t k = 0; k < 4; ++k) {
            config.seed = 1 + k;
            config.continues = k > 0;
            used->render(config, image);
        }
        change(config);
        config.seed = 5;
        used->render(config, image);
        config.continues = false;
        fresh->render(config, expected);
        std::printf("%s: brightness %.4f, %.4f without a past\n", name, image.stats.mean_luminance,
                    expected.stats.mean_luminance);
        CHECK(same_image(image, expected));
    };
    check("no more bounces", [](auto& c) { c.max_bounces = 0; });
    check("fewer bounces", [](auto& c) { c.max_bounces = 2; });
    check("no more filter", [](auto& c) { c.denoise = false; });
}

// The most samples there may be, more than that, and more than there is memory for.
void limits() {
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(scene::make_builtin_scene("cornell").session.current());
    hal::RenderOutput out, expected;
    for (const auto& c : {settings(hal::RenderMode::kFast, 1025, 16, 16),
                          settings(hal::RenderMode::kFast, 131072, 16, 16),
                          settings(hal::RenderMode::kFast, 16, 16384, 16384)})
        CHECK(test::throws([&] { backend->render(c, out); }));
    backend->render(settings(hal::RenderMode::kPathTrace, 2048, 16, 16), out);  // the reference mode may take more
    CHECK(out.linear.size() == 256);

    auto config = settings(hal::RenderMode::kFast, 1, 200, 113);
    auto fresh = hal::make_metal_backend();
    fresh->upload_snapshot(scene::make_builtin_scene("cornell").session.current());
    backend->render(config, out);
    // Over 100 GiB, even for a backend that takes the samples in turns. A second attempt must not take the first one for a success, and what fits still works.
    const auto huge = settings(hal::RenderMode::kFast, 1, 16384, 16384);
    CHECK(test::throws([&] { backend->render(huge, expected); }));
    CHECK(test::throws([&] { backend->render(huge, expected); }));
    fresh->render(config, expected);
    config.seed = 2;
    config.continues = true;
    backend->render(config, out);
    fresh->render(config, expected);
    CHECK(out.stats.nan_count == 0 && expected.stats.mean_luminance > 0);
    CHECK(std::abs(out.stats.mean_luminance / expected.stats.mean_luminance - 1) < 0.02);

    // Sums of so many bright samples would leave the range of half precision: in a room whose walls glow as
    // brightly as anything, every sample is near the top.
    Stage s;
    auto glowing = scene::make_material(vec3(0.95f), 1.0f, 0.0f, 0.0f);
    glowing.emission = vec3(1);
    scene::Mesh room = scene::make_box();
    for (std::size_t i = 0; i < room.indices.size(); i += 3) std::swap(room.indices[i], room.indices[i + 1]);
    s.add(s.mesh(room), s.material(glowing), scene::still(scene::scaling(vec3(4))));
    s.delta.set_camera({{0, 0, 1}, {0, 0, 0}, {0, 1, 0}, 40.0f});
    const auto snapshot = s.commit();
    backend->upload_snapshot(snapshot);
    auto many = settings(hal::RenderMode::kFast, 1024, 48, 27);
    many.max_bounces = 64;  // each of them adds almost as much as the one before
    backend->render(many, out);
    many.mode = hal::RenderMode::kPathTrace;
    many.spp = 2048;
    backend->render(many, expected);
    const double ratio = out.stats.mean_luminance / expected.stats.mean_luminance;
    std::printf("1024 spp in a glowing room: brightness %.4f of the reference, which is %.2f\n", ratio,
                expected.stats.mean_luminance);
    CHECK(std::abs(ratio - 1) < 0.01);
}

// In a room whose walls send back more light than they get, light grows beyond everything that half precision can hold.
// There it has to stay at the end of the range: one infinite pixel would make its whole neighbourhood NaN.
void light_beyond_the_range() {
    for (float specular : {0.05f, 1.0f}) {
        Stage s;
        auto glowing = scene::make_material(vec3(1.6f), 0.3f, 0.0f, specular);
        glowing.emission = vec3(1);
        scene::Mesh room = scene::make_box();
        for (std::size_t i = 0; i < room.indices.size(); i += 3) std::swap(room.indices[i], room.indices[i + 1]);
        s.add(s.mesh(room), s.material(glowing), scene::still(scene::scaling(vec3(4))));
        s.delta.set_camera({{0, 0, 1}, {0, 0, 0}, {0, 1, 0}, 60.0f});
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(s.commit());
        auto config = settings(hal::RenderMode::kFast, 1);
        config.max_bounces = 32;
        hal::RenderOutput out;
        std::uint64_t invalid = 0;
        float darkest = 1e30f, brightest = 0;
        for (std::uint32_t k = 0; k < 12; ++k) {
            config.seed = 1 + k;
            config.continues = k > 0;
            backend->render(config, out);
            invalid += out.stats.nan_count + out.stats.inf_count;
        }
        for (Vec3 c : out.linear) {
            darkest = std::min(darkest, max_component(c));
            brightest = std::max(brightest, max_component(c));
        }
        std::printf("a room that amplifies light: %llu invalid samples or pixels, radiance from %.3g to %.3g\n",
                    static_cast<unsigned long long>(invalid), static_cast<double>(darkest), static_cast<double>(brightest));
        CHECK(invalid == 0 && darkest > 100 && std::isfinite(brightest));
    }
}

// In an image of a single row the tiles in which changes are looked for are as wide as in any other. If they were
// not, some of them would be left as the last image has left them.
void one_row() {
    auto program = scene::make_builtin_scene("moving_shadow");
    const auto run = [&](hal::RenderBackend& backend) {
        std::vector<hal::RenderOutput> frames(6);
        for (std::uint32_t k = 0; k < frames.size(); ++k) {
            backend.upload_snapshot(program.session.commit(program.evaluate(0.05f * static_cast<float>(k))));
            auto config = settings(hal::RenderMode::kFast, 2, 512, 1);
            config.seed = 1 + k;
            config.continues = k > 0;
            backend.render(config, frames[k]);
        }
        return frames;
    };
    auto fresh = hal::make_metal_backend(), used = hal::make_metal_backend();
    auto busy = scene::make_builtin_scene("multilight");
    for (std::uint32_t k = 0; k < 3; ++k) {
        auto camera = busy.session.current().state->camera;
        used->upload_snapshot(busy.session.commit(
            scene::SceneDelta().set_camera(camera).set_environment(vec3(k % 2 ? 0.02f : 3.0f))));
        auto config = settings(hal::RenderMode::kFast, 2, 512, 64);
        config.seed = 1 + k;
        config.continues = k > 0;
        hal::RenderOutput out;
        used->render(config, out);
    }
    const auto a = run(*fresh), b = run(*used);
    for (std::size_t k = 0; k < a.size(); ++k) CHECK(same_image(a[k], b[k]));
}

}  // namespace

int main() {
    moving_lights();
    outlines();
    changes_leave_no_gap();
    settings_may_change();
    limits();
    light_beyond_the_range();
    one_row();
    return test::finish();
}
