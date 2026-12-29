// What an animated studio shot needs: morph targets, things that come and go, lamps that the camera does not see, a backdrop
// with a gradient and colours that reach the display as they are.
#include <filesystem>
#include <memory>

#include <unistd.h>

#include "glb_arm.hpp"
#include "io/gltf_loader.hpp"
#include "io/scene_file.hpp"
#include "sora/shared/texture.h"
#include "sora/shared/tonemap.h"
#include "test_util.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

std::filesystem::path directory;

bool near(float a, float b, float tolerance = 1e-5f) { return std::abs(a - b) <= tolerance; }
bool near(Vec3 a, Vec3 b, float tolerance = 1e-5f) {
    return near(a.x, b.x, tolerance) && near(a.y, b.y, tolerance) && near(a.z, b.z, tolerance);
}

struct Stage {
    SceneSession session;
    SceneDelta delta;

    struct Thing {
        Handle<MaterialDesc> material;
        Handle<Instance> instance;
    };
    Thing add(Mesh m, MaterialDesc material, const MotionTransform& at) {
        const auto mesh = session.reserve_mesh();
        const Thing t{session.reserve_material(), session.reserve_instance()};
        delta.set_mesh(mesh, std::move(m)).set_material(t.material, material).set_instance(t.instance, {mesh, t.material, at, true});
        return t;
    }
    Thing add(Mesh m, MaterialDesc material, const Affine& at) { return add(std::move(m), material, still(at)); }
    Snapshot commit() { return session.commit(std::exchange(delta, {})); }
};

MaterialDesc matte(float albedo) { return make_material(vec3(albedo), 1.0f, 0.0f, 0.0f); }

constexpr std::uint32_t kWidth = 128, kHeight = 72;
hal::RenderConfig settings(std::uint32_t spp, hal::RenderMode mode = hal::RenderMode::kPathTrace) {
    hal::RenderConfig c;
    c.width = kWidth;
    c.height = kHeight;
    c.spp = spp;
    c.max_bounces = 3;
    c.mode = mode;
    return c;
}

hal::RenderOutput render(hal::RenderBackend& backend, const Snapshot& snapshot, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.upload_snapshot(snapshot);
    backend.render(config, out);
    CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
    for (const Vec3 c : out.linear) CHECK(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z));
    return out;
}
hal::RenderOutput render(const char* backend, const Snapshot& snapshot, const hal::RenderConfig& config) {
    return render(*hal::make_backend(backend), snapshot, config);
}

// The mean of several images, to the noise of which each one adds its own.
test::Image average(const Snapshot& snapshot, hal::RenderMode mode, std::uint32_t spp, int count) {
    auto backend = hal::make_backend("metal");
    test::Image sum(std::size_t{kWidth} * kHeight * 3, 0.0);
    for (int k = 0; k < count; ++k) {
        auto config = settings(spp, mode);
        config.seed = 100 + static_cast<std::uint32_t>(k);
        const test::Image image = test::to_image(render(*backend, snapshot, config));
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += image[i] / count;
    }
    return sum;
}

void compare_modes(const char* label, const Snapshot& snapshot, double tile_limit) {
    const test::Image fast = average(snapshot, hal::RenderMode::kFast, 4, 8),
                      pt = average(snapshot, hal::RenderMode::kPathTrace, 256, 4);
    double worst = 0;
    constexpr int kSide = 8;  // pixels
    for (int y = 0; y < static_cast<int>(kHeight); y += kSide)
        for (int x = 0; x < static_cast<int>(kWidth); x += kSide) {
            const auto part = test::region_mean(kWidth, x, x + kSide, y, y + kSide, 3);
            worst = std::max(worst, std::abs(part(fast) / part(pt) - 1));
        }
    const auto all = test::region_mean(kWidth, 0, kWidth, 0, kHeight, 3);
    std::printf("  %-40s fast %.5f, pt %.5f, worst tile %.2f%%\n", label, all(fast), all(pt), 100 * worst);
    CHECK(std::abs(all(fast) / all(pt) - 1) < 0.01);
    CHECK(worst < tile_limit);
}

void standard_tone_map() {
    std::printf("tone map\n");
    const auto shown = [](Vec3 c, float exposure = 1.0f) { return display_transform(kFilmStandard, c, exposure); };
    // Reference values of IEC 61966-2-1.
    CHECK(near(shown(vec3(0.18f, 0.5f, 0.001f)), vec3(0.461356f, 0.735357f, 0.01292f), 1e-4f));
    CHECK(shown(vec3(0.0f)) == vec3(0.0f) && near(shown(vec3(1.0f)), vec3(1.0f), 1e-6f));
    CHECK(near(shown(vec3(3.0f, 0.2f, -1.0f)), vec3(1.0f, shown(vec3(0.2f)).y, 0.0f), 1e-6f));  // each channel on its own
    CHECK(shown(vec3(0.1f, 0.2f, 0.3f), 2.0f) == shown(vec3(0.2f, 0.4f, 0.6f)));
    const Vec3 bad = shown(vec3(NAN, INFINITY, 0.5f));
    CHECK(bad.x == 0.0f && near(bad.y, 1.0f, 1e-6f));

    // A pastel colour arrives as it was picked, which is what AgX does not do. All backends agree.
    Stage s;
    s.add(make_quad(), matte(0.5f), translation({0, -100, 0}));
    const Vec3 pastel = vec3(srgb_to_linear(250 / 255.0f), srgb_to_linear(200 / 255.0f), srgb_to_linear(210 / 255.0f));
    s.delta.set_environment(pastel);
    const Snapshot snapshot = s.commit();
    auto config = settings(1);
    for (const char* backend : {"cpu", "metal"}) {
        config.look.film = kFilmStandard;
        const auto standard = render(backend, snapshot, config);
        CHECK(standard.rgba8[0] == 250 && standard.rgba8[1] == 200 && standard.rgba8[2] == 210);
        config.look.film = kFilmOff;
        CHECK(render(backend, snapshot, config).rgba8[0] < 240);
    }

    // One backend goes from one to the other and back, with and without the optics, which have a kernel of their own.
    auto metal = hal::make_backend("metal");
    for (const float vignette : {0.0f, 0.4f, 0.0f}) {
        config.look.vignette = vignette;
        for (const std::uint32_t film : {kFilmStandard, kFilmOff, kFilmStandard}) {
            config.look.film = film;
            const auto ours = render(*metal, snapshot, config).rgba8, theirs = render("cpu", snapshot, config).rgba8;
            for (std::size_t i = 0; i < theirs.size(); ++i) CHECK(std::abs(int{ours[i]} - int{theirs[i]}) <= 1);
        }
    }
}

// Above a floor hangs a lamp, in front of a wall and in the middle of the picture.
struct Studio : Stage {
    Thing lamp;
    explicit Studio(const MotionTransform& lamp_at = still(translation({0, 1.2f, 0}) * rotation_x(kPi * 0.5f) * scaling({1.2f, 1, 0.8f})),
                    MaterialDesc lamp_is = make_emitter(vec3(6.0f))) {
        add(make_quad(), matte(0.6f), scaling({12, 1, 12}));
        add(make_quad(), make_material({0.3f, 0.5f, 0.6f}, 1.0f, 0.0f, 0.0f), translation({0, 0, -3}) * rotation_x(kPi * 0.5f) * scaling({12, 1, 12}));
        lamp = add(make_quad(), lamp_is, lamp_at);
        delta.set_environment(vec3(0.2f));
        Camera camera;
        camera.position = {0, 1.2f, 5};
        camera.target = {0, 1.0f, 0};
        camera.vfov_deg = 45.0f;
        delta.set_camera(camera);
    }
};

void hidden_lamps() {
    std::printf("lamps that the camera does not see\n");
    // Nothing but a lamp in front of the sky.
    for (const char* backend : {"cpu", "metal"}) {
        Stage s;
        const auto lamp = s.add(make_quad(), make_emitter(vec3(9.0f)), rotation_x(kPi * 0.5f));
        s.delta.set_environment(vec3(0.25f));
        const auto seen = render(backend, s.commit(), settings(4));
        CHECK(seen.linear[kHeight / 2 * kWidth + kWidth / 2].x > 8.9f);
        s.delta.set_camera_visible(lamp.material, false);
        const Snapshot hidden = s.commit();
        CHECK((features(*hidden.state) & kFeatureHidden) != 0 && !same_world(*hidden.previous, *hidden.state));
        for (const Vec3 c : render(backend, hidden, settings(4)).linear) CHECK(c == vec3(0.25f));
        s.delta.set_camera_visible(lamp.material, true);
        CHECK((features(*s.commit().state) & kFeatureHidden) == 0);
    }

    // The floor gets the same light to the bit, and where the lamp was there is the wall.
    Studio s;
    const Snapshot seen = s.commit();
    s.delta.set_camera_visible(s.lamp.material, false);
    const Snapshot hidden = s.commit();
    const auto before = render("metal", seen, settings(64)), after = render("metal", hidden, settings(64)),
               cpu = render("cpu", hidden, settings(64));
    const std::size_t floor = std::size_t{kWidth} * (kHeight - 12), middle = std::size_t{kWidth} * 28 + kWidth / 2;
    CHECK(std::equal(before.linear.begin() + static_cast<std::ptrdiff_t>(floor), before.linear.end(),
                     after.linear.begin() + static_cast<std::ptrdiff_t>(floor)));
    CHECK(before.linear[middle].x > 5.0f && after.linear[middle].x < 1.0f && after.linear[middle].z > after.linear[middle].x);
    CHECK(near(static_cast<float>(cpu.stats.mean_luminance), static_cast<float>(after.stats.mean_luminance), 2e-3f));

    compare_modes("a lamp in front of a wall", hidden, 0.04);
    // The outline of a lamp that moves is drawn in many steps, one with holes not at all.
    const Affine at = rotation_x(kPi * 0.5f) * scaling({1.2f, 1, 0.8f});
    Studio moving({translation({-0.2f, 1.2f, 0}) * at, translation({0.2f, 1.2f, 0}) * at});
    moving.delta.set_camera_visible(moving.lamp.material, false);
    compare_modes("one that moves", moving.commit(), 0.05);
    MaterialDesc half = make_emitter(vec3(12.0f));
    half.opacity = 0.5f;
    Studio holes(still(translation({0, 1.2f, 0}) * at), half);
    holes.delta.set_camera_visible(holes.lamp.material, false);
    compare_modes("one that is half there", holes.commit(), 0.04);

    // A mirror shows it: the lamp is behind the camera, so that nothing at all may change.
    Stage m;
    m.add(make_quad(), make_material(vec3(0.9f), 0.05f, 1.0f), rotation_x(kPi * 0.5f) * scaling({6, 1, 6}));
    const auto lamp = m.add(make_quad(), make_emitter(vec3(5.0f)), translation({0, 0, 8}) * rotation_x(-kPi * 0.5f) * scaling({2, 1, 2}));
    const auto with = render("metal", m.commit(), settings(16));
    m.delta.set_camera_visible(lamp.material, false);
    const auto without = render("metal", m.commit(), settings(16));
    CHECK(with.stats.mean_luminance > 0.1 && with.linear == without.linear);
}

void gradients() {
    std::printf("gradient backdrop\n");
    const Vec3 top{0.9f, 0.6f, 0.7f}, bottom{0.2f, 0.4f, 0.6f};
    const auto shown = [](const TextureDesc& map, Vec3 d) {
        const std::vector<Texel> all = texels(map);
        const Vec2 uv = equirect_uv(d);
        const auto row = std::min(static_cast<std::uint32_t>((1.0f - uv.y) * static_cast<float>(map.height)), map.height - 1);
        return all[std::size_t{row} * map.width].color;
    };
    const TextureDesc whole = make_gradient({top, bottom});
    CHECK(near(shown(whole, {0, 1, 0}), top, 1e-3f) && near(shown(whole, {0, -1, 0}), bottom, 1e-3f));
    CHECK(near(shown(whole, {0, 0, -1}), lerp(bottom, top, 0.5f), 2e-3f));
    const TextureDesc narrow = make_gradient({top, bottom, -10, 20});
    const float low = std::sin(-10 * kPi / 180), high = std::sin(20 * kPi / 180);
    CHECK(shown(narrow, normalize(vec3(0, -0.5f, 1))) == bottom && near(shown(narrow, normalize(vec3(0, 0.5f, 1))), top));
    CHECK(near(shown(narrow, {1, 0, 0}), lerp(bottom, top, -low / (high - low)), 5e-3f));
    for (const auto& [from, to] : {std::pair{10.0f, 10.0f}, {20.0f, 0.0f}, {-91.0f, 0.0f}, {0.0f, NAN}})
        CHECK(test::throws([&] { make_gradient({top, bottom, from, to}); }));

    // The camera sees it, and it lights a white floor by (top + bottom) / 2 + (top - bottom) / 3, in all modes.
    Stage s;
    s.add(make_quad(), matte(1.0f), translation({0, -1, 0}) * scaling({400, 1, 400}));
    Camera camera;
    camera.position = {0, 0, 0};
    camera.target = {0, 0, -1};
    camera.vfov_deg = 60;
    s.delta.set_camera(camera).set_environment_map(whole);
    const Snapshot snapshot = s.commit();
    auto once = settings(256);
    once.max_bounces = 1;
    auto fast = once;
    fast.mode = hal::RenderMode::kFast;
    fast.spp = 64;
    const Vec3 lit = (top + bottom) * 0.5f + (top - bottom) / 3.0f;
    for (const auto& [backend, config] : {std::pair{"cpu", once}, {"metal", once}, {"metal", fast}}) {
        const test::Image image = test::to_image(render(backend, snapshot, config));
        const float height = std::sin(std::atan(std::tan(kPi / 6) * (1 - 2 * 4.5f / kHeight)));
        const Vec3 sky = lerp(bottom, top, 0.5f + 0.5f * height);
        for (int c = 0; c < 3; ++c) {
            const auto wide = [&](Vec3 v) { return c == 0 ? v.x : c == 1 ? v.y : v.z; };
            const double above = test::region_mean(kWidth, 60, 68, 4, 5, c)(image),
                         below = test::region_mean(kWidth, 0, kWidth, 60, 72, c)(image);
            CHECK(std::abs(above / static_cast<double>(wide(sky)) - 1) < 0.01);
            CHECK(std::abs(below / static_cast<double>(wide(lit)) - 1) < 0.02);
        }
    }
}

void things_that_vanish() {
    std::printf("things without extent\n");
    Mesh dot = make_sphere(1);
    for (Vec3& p : dot.positions) p = vec3(0.3f, 0.5f, 0.0f);
    const auto spp = [](const char* mode) { return settings(8, *mode == 'f' ? hal::RenderMode::kFast : hal::RenderMode::kPathTrace); };
    const std::pair<const char*, const char*> kinds[] = {{"cpu", "pt"}, {"metal", "pt"}, {"metal", "fast"}};
    for (const auto& [backend, mode] : kinds) {
        const auto plain = render(backend, Studio().commit(), spp(mode));
        // Flattened by either key or both, to a point, a line or a sheet; a lamp among them takes its light along.
        Studio s;
        const Affine there = translation({0.5f, 0.5f, 1});
        for (const Vec3 size : {vec3(0.0f), vec3(1, 0, 0), vec3(0, 1, 1), vec3(1e-20f)})
            for (const auto& [open, close] : {std::pair{size, size}, {vec3(1.0f), size}, {size, vec3(1.0f)}}) {
                s.add(make_sphere(2), matte(0.2f), {there * scaling(open), there * scaling(close)});
                s.add(make_sphere(1), make_emitter(vec3(50.0f)), {there * scaling(open), there * scaling(close)});
            }
        const Snapshot flat = s.commit();
        CHECK(build_draw_list(*flat.state).instances.size() == 3);
        CHECK(render(backend, flat, spp(mode)).linear == plain.linear);
        // Triangles without a surface are there, but nothing meets them, and as lamps they send nothing.
        Studio points;
        points.add(dot, matte(0.2f), identity());
        points.add(dot, make_emitter(vec3(50.0f)), identity());
        const auto image = render(backend, points.commit(), spp(mode));
        CHECK(std::abs(image.stats.mean_luminance / plain.stats.mean_luminance - 1) < 0.02);
        // Nothing is left.
        Stage empty;
        empty.add(make_sphere(2), matte(0.5f), scaling(vec3(0.0f)));
        empty.delta.set_environment(vec3(0.5f));
        for (const Vec3 c : render(backend, empty.commit(), spp(mode)).linear) CHECK(near(c, vec3(0.5f), 1e-3f));
    }

    // What is flat does not shift the history of what comes after it.
    const auto sequence = [&](bool dots) {
        Stage t;
        Stage::Thing flat[2];
        if (dots)
            for (auto& f : flat) f = t.add(make_sphere(1), matte(0.2f), scaling(vec3(0.0f)));
        const auto left = t.add(make_sphere(3), matte(0.6f), translation({-0.8f, 0.6f, 0}) * scaling(vec3(0.5f)));
        t.add(make_sphere(3), matte(0.3f), translation({0.8f, 0.6f, 0}) * scaling(vec3(0.5f)));
        t.add(make_quad(), make_emitter(vec3(12.0f)), translation({0, 2.5f, 0}) * rotation_x(kPi));
        t.delta.set_environment(vec3(0.1f));
        auto metal = hal::make_backend("metal");
        auto c = settings(1, hal::RenderMode::kFast);
        std::vector<Vec3> all;
        for (int k = 0; k < 6; ++k, ++c.seed, c.continues = true) {
            const auto image = render(*metal, t.commit(), c).linear;
            all.insert(all.end(), image.begin(), image.end());
            t.delta.set_transform(left.instance, still(translation({-0.8f + 0.05f * static_cast<float>(k), 0.6f, 0}) * scaling(vec3(0.5f))));
        }
        return all;
    };
    CHECK(sequence(true) == sequence(false));

    // In the middle of a sequence of the fast mode: once a thing has gone, nothing of it stays behind.
    Studio s;
    const auto ball = s.add(make_sphere(3), matte(0.05f), translation({1.2f, 0.6f, 1}) * scaling(vec3(0.6f)));
    s.delta.set_visible(ball.instance, false);
    auto backend = hal::make_backend("metal");
    auto config = settings(1, hal::RenderMode::kFast);
    const auto play = [&](int frames) {
        hal::RenderOutput out;
        for (int k = 0; k < frames; ++k, ++config.seed, config.continues = true) out = render(*backend, s.commit(), config);
        return test::to_image(out);
    };
    const auto where = test::region_mean(kWidth, 82, 96, 34, 48, 3);
    const double before = where(play(8));
    s.delta.set_visible(ball.instance, true);
    const double during = where(play(1));
    s.delta.set_visible(ball.instance, false);
    const double after = where(play(1));
    std::printf("  a ball in the way: %.4f, %.4f, %.4f\n", before, during, after);
    CHECK(during < 0.6 * before && std::abs(after / before - 1) < 0.08);
}

std::string n(int v) { return std::to_string(v); }

// A square that faces +z. Its first target lifts the upper edge by one and turns the normals there to -x, the second one,
// which is sparse, moves a single corner by (-1, 0, 0). `more` holds further members of the root object.
struct Shape {
    test::arm::Glb g;
    std::string primitive;
    Shape() {
        const int points = g.add(std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}, 5126, "VEC3", 3);
        const int normals = g.add(std::vector<float>{0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1}, 5126, "VEC3", 3);
        const int lift = g.add(std::vector<float>{0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}, 5126, "VEC3", 3);
        const int turn = g.add(std::vector<float>{0, 0, 0, 0, 0, 0, -1, 0, -1, -1, 0, -1}, 5126, "VEC3", 3);
        const int corner = g.add(std::vector<std::uint8_t>{3}, 5121, "SCALAR", 1);
        const int away = g.add(std::vector<float>{-1, 0, 0}, 5126, "VEC3", 3);
        const int sparse = g.add_sparse(4, 1, corner, 5121, away);
        const int indices = g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
        primitive = "{\"attributes\":{\"POSITION\":" + n(points) + ",\"NORMAL\":" + n(normals) + "},\"indices\":" + n(indices) +
                    ",\"targets\":[{\"POSITION\":" + n(lift) + ",\"NORMAL\":" + n(turn) + "},{\"POSITION\":" + n(sparse) + "}]}";
    }
    // A sampler with these keys.
    std::string sampler(const std::vector<float>& times, const std::vector<float>& values, const char* mode = "LINEAR") {
        const int input = g.add(times, 5126, "SCALAR", 1), output = g.add(values, 5126, "SCALAR", 1);
        return "{\"input\":" + n(input) + ",\"output\":" + n(output) + ",\"interpolation\":\"" + mode + "\"}";
    }
    std::string write(const std::string& members) const {
        const std::string path = (directory / "shape.glb").string();
        test::arm::write(path, g.finish(members));
        return path;
    }
    io::GltfScene load(const std::string& members) const { return io::load_gltf(write(members)); }
};

const Mesh& mesh_of(const SceneState& state, std::size_t instance) {
    return *state.meshes[state.instances[instance].value->mesh.index].value->data;
}

void morph_targets() {
    std::printf("morph targets\n");
    Shape s;
    const std::string weights = s.sampler({0, 1, 2}, {0, 0, 1, 0, 0.5f, -1});
    const std::string meshes = "\"meshes\":[{\"weights\":[0,1],\"primitives\":[" + s.primitive + "]}]";
    // The first node is animated, the second one has the weights of the mesh, the third and fourth none.
    auto gltf = s.load("\"nodes\":[{\"mesh\":0},{\"mesh\":0},{\"mesh\":0,\"weights\":[0,0]},{\"mesh\":0,\"weights\":[0,0]}]," + meshes +
                       ",\"animations\":[{\"samplers\":[" + weights + "],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"weights\"}}]}]");
    const auto told = [&](const char* what) {
        return std::any_of(gltf.data->warnings.begin(), gltf.data->warnings.end(), [&](const std::string& w) { return w.find(what) != std::string::npos; });
    };
    CHECK(!told("morph") && gltf.data->animated() && gltf.data->deforms() && gltf.data->skinned.empty() && gltf.data->morphed.size() == 1);
    CHECK(io::memory_demand(gltf).deforming_meshes.size() == 1);
    auto& session = gltf.program.session;
    const auto state = [&]() -> const SceneState& { return *session.current().state; };
    CHECK(state().meshes.size() == 3 && state().instances[2].value->mesh == state().instances[3].value->mesh);
    CHECK(mesh_of(state(), 0).positions[3] == vec3(0, 1, 0) && mesh_of(state(), 2).positions[3] == vec3(0, 1, 0));
    CHECK(mesh_of(state(), 1).positions[3] == vec3(-1, 1, 0));

    for (const auto& [time, first, second] : {std::array{0.5f, 0.5f, 0.0f}, {1.0f, 1.0f, 0.0f}, {1.5f, 0.75f, -0.5f}, {9.0f, 0.5f, -1.0f}}) {
        const auto snapshot = session.commit(gltf.program.evaluate(time));
        CHECK(snapshot.dirty == DirtyBits::Points);
        const Mesh& now = mesh_of(state(), 0);
        CHECK(near(now.positions[0], vec3(0.0f)) && near(now.positions[1], vec3(1, 0, 0)));
        CHECK(near(now.positions[2], vec3(1, 1 + first, 0)) && near(now.positions[3], vec3(-second, 1 + first, 0)));
        CHECK(near(now.normals[0], vec3(0, 0, 1)) && near(now.normals[2], normalize(vec3(-first, 0, 1 - first))));
    }

    // Both backends draw the shape of the moment. After the first change Metal only refits.
    for (const char* name : {"cpu", "metal"}) {
        auto backend = hal::make_backend(name);
        const auto rest = render(*backend, session.commit(gltf.program.evaluate(0.0f)), settings(4));
        std::uint32_t refits = 0;
        for (const float t : {0.25f, 0.5f, 0.75f, 1.0f}) {
            const auto snapshot = session.commit(gltf.program.evaluate(t));
            const auto stats = backend->upload_snapshot(snapshot);
            refits += stats.blas_refits;
            CHECK(stats.blas_builds + stats.blas_refits == 1 && stats.index_bytes == 0);
        }
        const auto lifted = render(*backend, session.current(), settings(4)), fresh = render(name, session.current(), settings(4));
        CHECK(lifted.linear != rest.linear);
        CHECK(near(static_cast<float>(lifted.stats.mean_luminance), static_cast<float>(fresh.stats.mean_luminance), 1e-5f));
        CHECK(*name == 'c' || refits > 0);
    }

    // The shutter divides the motion as it does for skins, and only while there is any.
    CHECK(gltf.shutter_cuts(0.0f, 0.02f, 8).size() == 9 && gltf.shutter_cuts(5.0f, 5.02f, 8).size() == 2);

    // Nodes that hold the same shape share it.
    Shape held;
    const auto three = held.load("\"nodes\":[{\"mesh\":0,\"weights\":[1,0]},{\"mesh\":0},{\"mesh\":0,\"weights\":[1,0]},{\"mesh\":0,\"weights\":[0,0]}],"
                                 "\"meshes\":[{\"primitives\":[" + held.primitive + "]}]");
    const auto& nodes = three.program.session.current().state->instances;
    CHECK(three.program.session.current().state->meshes.size() == 2 && three.data->morphed.empty());
    CHECK(nodes[0].value->mesh.index == nodes[2].value->mesh.index && nodes[1].value->mesh.index == nodes[3].value->mesh.index &&
          nodes[0].value->mesh.index != nodes[1].value->mesh.index);

    // Nodes that turn inside out have two meshes, and both follow.
    Shape turning;
    const std::string both = turning.sampler({0, 1}, {0, 0, 1, 0});
    const int times = turning.g.add(std::vector<float>{0, 1}, 5126, "SCALAR", 1);
    const int scales = turning.g.add(std::vector<float>{1, 1, 1, -1, 1, 1}, 5126, "VEC3", 3);
    auto mirrored = turning.load("\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[" + turning.primitive + "]}],\"animations\":[{\"samplers\":[" + both +
                                 ",{\"input\":" + n(times) + ",\"output\":" + n(scales) + "}],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,"
                                 "\"path\":\"weights\"}},{\"sampler\":1,\"target\":{\"node\":0,\"path\":\"scale\"}}]}]");
    CHECK(mirrored.data->morphed.at(0).handles.size() == 2);
    mirrored.program.session.commit(mirrored.program.evaluate(1.0f));
    const Mesh& other = mesh_of(*mirrored.program.session.current().state, 0);
    CHECK(other.positions[2] == vec3(1, 2, 0) && other.indices == (std::vector<std::uint32_t>{0, 2, 1, 0, 3, 2}));

    // Morph targets come before the joints. This one follows a joint that lies one to the right.
    Shape skinned;
    const std::string morph = skinned.sampler({0, 1}, {0, 0, 1, 0});
    const int joints = skinned.g.add(std::vector<std::uint8_t>(16, 0), 5121, "VEC4", 4);
    const int shares = skinned.g.add(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, 5126, "VEC4", 4);
    std::string primitive = skinned.primitive;
    primitive.insert(primitive.find("\"POSITION\""), "\"JOINTS_0\":" + n(joints) + ",\"WEIGHTS_0\":" + n(shares) + ",");
    auto arm = skinned.load("\"nodes\":[{\"mesh\":0,\"skin\":0},{\"translation\":[1,0,0]}],\"skins\":[{\"joints\":[1]}],\"meshes\":[{\"primitives\":[" +
                            primitive + "]}],\"animations\":[{\"samplers\":[" + morph + "],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"weights\"}}]}]");
    CHECK(arm.data->skinned.size() == 1 && arm.data->skinned[0].animated && arm.data->morphed.empty());
    arm.program.session.commit(arm.program.evaluate(1.0f));
    CHECK(near(mesh_of(*arm.program.session.current().state, 0).positions[2], vec3(2, 2, 0)));
    CHECK(near(mesh_of(*arm.program.session.current().state, 0).normals[2], vec3(-1, 0, 0)));

    // Files that do not add up.
    const auto broken = [&](const std::string& nodes, const std::string& more) {
        return test::throws([&] { s.load("\"nodes\":[" + nodes + "]," + meshes + more); });
    };
    CHECK(broken("{\"mesh\":0,\"weights\":[1]}", ""));
    Shape few;
    const std::string one = few.sampler({0, 1}, {0, 1}), odd = few.sampler({0, 1}, {0, 1, 0});
    for (const std::string& sampler : {one, odd})
        CHECK(test::throws([&] {
            few.load("\"nodes\":[{\"mesh\":0}]," + meshes + ",\"animations\":[{\"samplers\":[" + sampler +
                     "],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"weights\"}}]}]");
        }));
    Shape outside;
    const int beyond = outside.g.add(std::vector<std::uint8_t>{4}, 5121, "SCALAR", 1), by = outside.g.add(std::vector<float>{1, 0, 0}, 5126, "VEC3", 3);
    const int wrong = outside.g.add_sparse(4, 1, beyond, 5121, by);
    CHECK(test::throws([&] {
        outside.load("\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"weights\":[1],\"primitives\":[{\"attributes\":{\"POSITION\":0},\"targets\":[{\"POSITION\":" +
                     n(wrong) + "}]}]}]");
    }));
}

void visibility() {
    std::printf("visibility\n");
    // At 30 frames per second: node 1, below node 0, goes away at frame 4 and comes back at frame 9; node 3 is never there.
    Shape s;
    const int times = s.g.add(std::vector<float>{0, 4 / 30.0f, 9 / 30.0f}, 5126, "SCALAR", 1);
    const int shown = s.g.add(std::vector<std::uint8_t>{1, 0, 1}, 5121, "SCALAR", 1);
    const std::string document =
        "\"extensionsUsed\":[\"KHR_node_visibility\",\"KHR_animation_pointer\"],"
        "\"nodes\":[{\"children\":[1]},{\"mesh\":0},{\"mesh\":0,\"translation\":[2,0,0]},"
        "{\"mesh\":0,\"extensions\":{\"KHR_node_visibility\":{\"visible\":false}}}],"
        "\"meshes\":[{\"primitives\":[" + s.primitive + "]}],\"animations\":[{\"samplers\":[{\"input\":" + n(times) + ",\"output\":" + n(shown) +
        ",\"interpolation\":\"STEP\"}],\"channels\":[{\"sampler\":0,\"target\":{\"path\":\"pointer\",\"extensions\":{\"KHR_animation_pointer\":"
        "{\"pointer\":\"/nodes/0/extensions/KHR_node_visibility/visible\"}}}}]}]";
    auto gltf = s.load(document);
    CHECK(gltf.data->warnings.size() == 2);  // no camera and no light
    auto& session = gltf.program.session;
    CHECK(session.current().state->instances.size() == 2 && session.current().state->instances[0].value->visible);
    CHECK(gltf.data->animated() && !gltf.data->deforms());
    for (int frame = 0; frame < 12; ++frame) {
        const auto snapshot = session.commit(gltf.program.evaluate(static_cast<float>(frame / 30.0)));
        CHECK(snapshot.state->instances[0].value->visible == (frame < 4 || frame >= 9));
        CHECK(snapshot.state->instances[1].value->visible && snapshot.dirty == DirtyBits::Visibility);
    }
    // A change while the shutter is open is a cut.
    const std::vector<float> cuts = gltf.shutter_cuts(3.5f / 30, 4.5f / 30, 8);
    CHECK(cuts.size() == 3 && near(cuts[1], 0.5f, 1e-3f));
    CHECK(gltf.shutter_cuts(4.0f / 30, 4.5f / 30, 8).size() == 2);

    // While it is away both backends draw what they draw without it.
    session.commit(gltf.program.evaluate(0.2f));
    SceneSession alone = session;
    alone.commit(SceneDelta().remove_instance({0, session.current().state->instances[0].generation}));
    for (const char* backend : {"cpu", "metal"})
        CHECK(render(backend, session.current(), settings(4)).linear == render(backend, alone.current(), settings(4)).linear);

    // A scale of zero hides a node, too. It does not shrink while the shutter is open.
    Shape scaled;
    const int keys = scaled.g.add(std::vector<float>{0, 1, 2}, 5126, "SCALAR", 1);
    const int sizes = scaled.g.add(std::vector<float>{1, 1, 1, 0, 0, 0, 1, 1, 1}, 5126, "VEC3", 3);
    auto shrinks = scaled.load("\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[" + scaled.primitive + "]}],\"animations\":[{\"samplers\":[{\"input\":" +
                               n(keys) + ",\"output\":" + n(sizes) + "}],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"scale\"}}]}]");
    const auto drawn = [&](const SceneDelta& delta) {
        return build_draw_list(*shrinks.program.session.commit(delta).state).instances.size();
    };
    CHECK(drawn(shrinks.program.evaluate(0.0f)) == 1 && drawn(shrinks.program.evaluate(1.0f)) == 0 && drawn(shrinks.program.evaluate(2.0f)) == 1);
    CHECK(drawn(shrinks.evaluate_between(0.5f, 1.0f)) == 1 && drawn(shrinks.evaluate_between(1.0f, 1.5f)) == 0);

    // Pointers to anything else are left out, those to no node are mistakes.
    const auto pointing = [&](const std::string& to) {
        std::string changed = document;
        const std::string from = "/nodes/0/extensions/KHR_node_visibility/visible";
        changed.replace(changed.find(from), from.size(), to);
        return s.load(changed);
    };
    CHECK(pointing("/materials/0/alphaCutoff").data->visibility.empty());
    CHECK(test::throws([&] { pointing("/nodes/4/extensions/KHR_node_visibility/visible"); }));
    CHECK(test::throws([&] { pointing("/nodes/x/extensions/KHR_node_visibility/visible"); }));
    std::string cubic = document;
    cubic.replace(cubic.find("\"STEP\""), 6, "\"CUBICSPLINE\"");
    CHECK(test::throws([&] { s.load(cubic); }));
}

// A material that shines and fades by its animation: alpha goes from 1 to 0 within the first second and stays there, the strength
// of the emission from 0 to 4 within the second one, and the colour of it jumps at 1.5 s.
std::string lively(Shape& s, const std::string& mode = "BLEND", const std::string& more = "") {
    const int fade = s.g.add(std::vector<float>{0, 1}, 5126, "SCALAR", 1), glow = s.g.add(std::vector<float>{1, 2}, 5126, "SCALAR", 1),
              jump = s.g.add(std::vector<float>{0, 1.5f}, 5126, "SCALAR", 1);
    const int colors = s.g.add(std::vector<float>{0.2f, 0.4f, 0.6f, 1, 0.4f, 0.4f, 0.6f, 0}, 5126, "VEC4", 4),
              strengths = s.g.add(std::vector<float>{0, 4}, 5126, "SCALAR", 1),
              emissive = s.g.add(std::vector<float>{1, 0.5f, 0, 0, 0.5f, 1}, 5126, "VEC3", 3);
    const auto sampler = [](int in, int out, const char* how) {
        return "{\"input\":" + n(in) + ",\"output\":" + n(out) + ",\"interpolation\":\"" + how + "\"}";
    };
    const auto channel = [](int k, const std::string& to) {
        return "{\"sampler\":" + n(k) + ",\"target\":{\"path\":\"pointer\",\"extensions\":{\"KHR_animation_pointer\":{\"pointer\":\"/materials/" + to + "\"}}}}";
    };
    std::string primitive = s.primitive;
    primitive.insert(1, "\"material\":1,");
    return "\"extensionsUsed\":[\"KHR_animation_pointer\",\"KHR_materials_emissive_strength\"],"
           "\"materials\":[{\"name\":\"unused\"},{\"name\":\"ghost\",\"alphaMode\":\"" + mode + "\"" + more +
           ",\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"roughnessFactor\":0.7}}],"
           "\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[" + primitive + "]}],\"animations\":[{\"samplers\":[" +
           sampler(fade, colors, "LINEAR") + "," + sampler(glow, strengths, "LINEAR") + "," + sampler(jump, emissive, "STEP") + "],\"channels\":[" +
           channel(0, "1/pbrMetallicRoughness/baseColorFactor") + "," +
           channel(1, "1/extensions/KHR_materials_emissive_strength/emissiveStrength") + "," + channel(2, "1/emissiveFactor") + "," +
           channel(0, "0/pbrMetallicRoughness/baseColorFactor") + "," + channel(1, "1/pbrMetallicRoughness/roughnessFactor") + "]}]";
}

void animated_materials() {
    std::printf("animated materials\n");
    Shape s;
    auto gltf = s.load(lively(s));
    auto& session = gltf.program.session;
    // Of the pointers one is not followed. The scene is dark at first, which is no reason to light it.
    CHECK(gltf.data->warnings.size() == 2 && gltf.data->warnings[0].find("roughnessFactor") != std::string::npos);
    CHECK(is_black(session.current().state->environment) && gltf.data->lamps_change());
    CHECK(gltf.data->animated() && !gltf.data->deforms() && gltf.data->materials.size() == 1);
    const auto at = [&](float t) -> MaterialDesc {
        const auto snapshot = session.commit(gltf.program.evaluate(t));
        CHECK(snapshot.dirty == DirtyBits::Material);
        // The same kernels draw all of it.
        CHECK(features(*snapshot.state) == kFeatureCutouts);
        return *snapshot.state->materials[0].value;
    };
    CHECK(session.current().state->materials[0].value->opacity == 1 && features(*session.current().state) == kFeatureCutouts);
    CHECK(at(0).opacity == 1 && at(0.25f).opacity == 0.75f && at(1).opacity == 0 && at(5).opacity == 0);
    CHECK(near(at(0.5f).base_color, vec3(0.3f, 0.4f, 0.6f)) && at(0.5f).roughness == 0.7f);
    CHECK(is_black(at(1).emission) && near(at(1.25f).emission, vec3(1, 0.5f, 0)) && near(at(1.75f).emission, vec3(0, 1.5f, 3)));
    // An open shutter shows the middle, up to where something jumps.
    const auto cuts = gltf.shutter_cuts(1.4f, 1.6f, 8);
    CHECK(cuts.size() == 3 && near(cuts[1], 0.5f, 1e-3f));
    session.commit(gltf.evaluate_between(0.0f, 0.5f));
    CHECK(near(session.current().state->materials[0].value->opacity, 0.75f));

    // Without an alpha mode, alpha says nothing.
    Shape solid;
    auto opaque = solid.load(lively(solid, "OPAQUE"));
    opaque.program.session.commit(opaque.program.evaluate(1.0f));
    const SceneState& state = *opaque.program.session.current().state;
    CHECK(state.materials[0].value->opacity == 1 && near(state.materials[0].value->base_color, vec3(0.4f, 0.4f, 0.6f)) && features(state) == 0);
    // Alpha that stays at one needs no kernels for holes, and what never shines leaves the scene dark, which gets it a light. Colours
    // that change are no motion.
    Shape dull;
    std::string text = lively(dull);
    const auto put = [&](const std::string& from, const std::string& to) { text.replace(text.find(from), from.size(), to); };
    const int still = dull.g.add(std::vector<float>{0.2f, 0.4f, 0.6f, 1, 0.4f, 0.4f, 0.6f, 1}, 5126, "VEC4", 4);
    put("\"output\":" + n(still - 3), "\"output\":" + n(still));
    put("/materials/1/emissiveFactor", "/materials/1/nothing");
    auto matt = dull.load(text);
    CHECK(!matt.data->lamps_change() && !matt.data->moves() && matt.data->animated());
    CHECK(matt.program.session.current().state->environment == vec3(0.8f) && features(*matt.program.session.current().state) == 0);
    // An unlit material does not shine.
    Shape flat;
    auto unlit = flat.load(lively(flat, "MASK", ",\"extensions\":{\"KHR_materials_unlit\":{}}"));
    unlit.program.session.commit(unlit.program.evaluate(2.0f));
    CHECK(is_black(unlit.program.session.current().state->materials[0].value->emission) && !unlit.data->lamps_change());

    // What a scene file says of a material holds in every frame; the animation goes on with the rest.
    s.write(lively(s));
    const auto load = [](const std::string& text) {
        const std::string path = (directory / "lively.json").string();
        io::write_text(path, text);
        return io::load_scene_file(path);
    };
    auto file = load(R"({"gltf":"shape.glb","materials":{"ghost":{"base_color":[0.9,0.1,0.1],"clearcoat":1,"spot":{"beam_angle_deg":40}}}})");
    CHECK(features(*file.scene.program.session.current().state) == (kFeatureCutouts | kFeatureSpots | kFeatureLayers | kFeatureCoating));
    file.scene.program.session.commit(file.scene.program.evaluate(1.25f));
    const MaterialDesc m = *file.scene.program.session.current().state->materials[0].value;
    CHECK(near(m.base_color, vec3(0.9f, 0.1f, 0.1f)) && m.clearcoat == 1 && m.opacity == 0 && near(m.emission, vec3(1, 0.5f, 0)));
    file = load(R"({"gltf":{"path":"shape.glb","material_overrides":{"ghost":{"opacity":0.5,"emission":2}}}})");
    file.scene.program.session.commit(file.scene.program.evaluate(1.25f));
    const MaterialDesc fixed = *file.scene.program.session.current().state->materials[0].value;
    CHECK(fixed.opacity == 0.5f && fixed.emission == vec3(2) && near(fixed.base_color, vec3(0.4f, 0.4f, 0.6f)));

    // Files that do not add up.
    const auto pointing = [&](const std::string& from, const std::string& to) {
        Shape other;
        std::string text = lively(other);
        text.replace(text.find(from), from.size(), to);
        return test::throws([&] { other.load(text); });
    };
    CHECK(pointing("/materials/1/pbr", "/materials/2/pbr") && pointing("/materials/1/pbr", "/materials/x/pbr"));
    CHECK(pointing("/materials/1/pbrMetallicRoughness/baseColorFactor", "/materials/1/emissiveFactor"));  // four numbers per key
    SceneSession broken = session;
    const Handle<MaterialDesc> handle{0, session.current().state->materials[0].generation};
    CHECK(test::throws([&] { broken.commit(SceneDelta().edit_material(handle, {.opacity = 1.5f})); }));
    CHECK(test::throws([&] { broken.commit(SceneDelta().edit_material({7, 1}, {.opacity = 0.5f})); }));
}

// A lamp that is turned up and a ball that fades: in the middle of a sequence the fast mode shows what `pt` does, and neither the
// kernels nor the history start anew on the way.
void fades() {
    std::printf("fades within a sequence\n");
    for (const bool layered : {false, true}) {
        Stage stage;
        MaterialDesc skin = make_material({0.7f, 0.3f, 0.2f}, 0.5f);
        if (layered) skin.clearcoat = 1, skin.clearcoat_roughness = 0.2f, skin.sheen = 0.5f;
        stage.add(make_quad(), matte(0.5f), scaling({6, 1, 6}));
        const auto ball = stage.add(make_sphere(4), skin, translation({0, 0.8f, 0}) * scaling(vec3(0.7f)));
        const auto lamp = stage.add(make_quad(), make_emitter(vec3(0.0f)), translation({-1.5f, 3, 1}) * rotation_x(kPi));
        stage.delta.set_environment(vec3(0.15f)).set_camera({{0, 1.6f, 4}, {0, 0.7f, 0}, {0, 1, 0}, 40.0f});
        stage.delta.expect_changes(ball.material, {.opacity = true}).expect_changes(lamp.material, {.emission = true});
        stage.commit();
        auto fast = hal::make_backend("metal");
        test::Image shown(std::size_t{kWidth} * kHeight * 3, 0.0);
        constexpr std::uint32_t kFrames = 20, kKept = 4;
        for (std::uint32_t k = 0; k < kFrames; ++k) {
            const float t = std::min(static_cast<float>(k) / 14.0f, 1.0f);  // then it rests
            stage.delta.edit_material(ball.material, {.opacity = 1 - 0.6f * t}).edit_material(lamp.material, {.emission = vec3(9 * t)});
            auto config = settings(2, hal::RenderMode::kFast);
            config.seed = 40 + k;
            config.continues = k > 0;
            const auto out = render(*fast, stage.commit(), config);
            if (k > 0) CHECK(out.stats.waves == 1);  // a sequence that starts takes many
            if (k + kKept < kFrames) continue;
            const test::Image image = test::to_image(out);
            for (std::size_t i = 0; i < image.size(); ++i) shown[i] += image[i] / kKept;
        }
        const test::Image pt = average(stage.session.current(), hal::RenderMode::kPathTrace, 256, 4);
        double worst = 0;
        for (int y = 0; y < static_cast<int>(kHeight); y += 12)
            for (int x = 0; x < static_cast<int>(kWidth); x += 16) {
                const auto part = test::region_mean(kWidth, x, x + 16, y, y + 12, 3);
                worst = std::max(worst, std::abs(part(shown) / part(pt) - 1));
            }
        const auto all = test::region_mean(kWidth, 0, kWidth, 0, kHeight, 3);
        std::printf("  %-20s fast %.5f, pt %.5f, worst tile %.2f%%\n", layered ? "with layers" : "plain", all(shown), all(pt), 100 * worst);
        CHECK(std::abs(all(shown) / all(pt) - 1) < 0.02 && worst < 0.1);
    }
}

// The layers of clay, skin, cloth and lacquer in the fast mode, side by side with `pt`.
void layers() {
    std::printf("layers\n");
    const auto scene = [](auto change) {
        Stage stage;
        MaterialDesc m = make_material({0.65f, 0.3f, 0.2f}, 0.6f);
        change(m);
        stage.add(make_quad(), matte(0.5f), scaling({6, 1, 6}));
        stage.add(make_sphere(4), m, translation({0, 0.8f, 0}) * scaling(vec3(0.8f)));
        stage.add(make_quad(), make_emitter(vec3(8.0f)), translation({-1.5f, 3, 1}) * rotation_x(kPi));
        stage.delta.set_environment(vec3(0.3f)).set_camera({{0, 1.6f, 4}, {0, 0.7f, 0}, {0, 1, 0}, 40.0f});
        return stage.commit();
    };
    compare_modes("coat", scene([](auto& m) { m.clearcoat = 1, m.clearcoat_roughness = 0.1f; }), 0.06);
    compare_modes("coat on nothing", scene([](auto& m) { m.base_color = vec3(0.0f), m.specular = 0, m.clearcoat = 1, m.clearcoat_roughness = 0.3f; }), 0.08);
    compare_modes("coat on metal", scene([](auto& m) { m.metallic = 1, m.clearcoat = 0.7f; }), 0.06);
    compare_modes("sheen", scene([](auto& m) { m.sheen = 1; }), 0.06);
    compare_modes("light below", scene([](auto& m) { m.subsurface = 0.7f, m.subsurface_color = {0.9f, 0.3f, 0.2f}; }), 0.06);
    compare_modes("multiscatter", scene([](auto& m) { m.metallic = 1, m.roughness = 0.9f, m.multiscatter = 1; }), 0.06);
    // What stays out leaves the surface as it is without.
    const auto fast = [&](const Snapshot& s) { return render("metal", s, settings(2, hal::RenderMode::kFast)).linear; };
    CHECK(fast(scene([](auto& m) { m.thin = 1, m.subsurface = 1; })) == fast(scene([](auto&) {})));
}

void scene_files() {
    std::printf("scene files\n");
    const auto load = [](const std::string& text) {
        const std::string path = (directory / "scene.json").string();
        io::write_text(path, text);
        return io::load_scene_file(path);
    };
    const std::string things = R"("meshes":{"q":{"primitive":"quad"}},"instances":[{"mesh":"q","material":"lamp"}])";
    const auto file = load(R"({"look":{"tone_map":"standard"},"environment_map":{"gradient":{"top":[1,0.8,0.9],"bottom":0.5,"from_deg":-20}},
        "materials":{"lamp":{"emission":5,"camera_visible":false}},)" + things + "}");
    const SceneState& state = *file.scene.program.session.current().state;
    CHECK(file.look.tone_map == "standard" && state.hidden_from_camera == (std::set<std::uint32_t>{0}));
    CHECK(near(texels(*state.environment_map).front().color, vec3(1, 0.8f, 0.9f), 1e-4f));
    CHECK(near(texels(*state.environment_map).back().color, vec3(0.5f)));
    CHECK(load(R"({"materials":{"lamp":{"emission":5,"camera_visible":true}},)" + things + "}").scene.program.session.current().state->hidden_from_camera.empty());
    for (const char* bad : {R"("environment_map":{"gradient":{"top":1}})", R"("environment_map":{"gradient":{"top":1,"bottom":0},"sky":{}})",
                            R"("environment_map":{"gradient":{"top":1,"bottom":0,"from_deg":30,"to_deg":10}})",
                            R"("environment_map":{"gradient":{"top":1,"bottom":-1}})", R"("look":{"tone_map":"srgb"})",
                            R"("look":{"tone_map":"standard","film_stock":"neutral"})", R"("materials":{"m":{"camera_visible":1}})"})
        CHECK(test::throws([&] { load("{" + std::string(bad) + "}"); }));

    // It also changes a material of a glTF file, which its animation leaves alone.
    Shape s;
    const std::string weights = s.sampler({0, 1}, {0, 0, 1, 0});
    std::string primitive = s.primitive;
    primitive.insert(1, "\"material\":0,");
    s.write("\"materials\":[{\"name\":\"key\",\"emissiveFactor\":[1,1,1]}],\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[" + primitive +
            "]}],\"animations\":[{\"samplers\":[" + weights + "],\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"weights\"}}]}]");
    auto both = load(R"({"gltf":"shape.glb","environment":[0.3,0.3,0.3],"materials":{"key":{"camera_visible":false}}})");
    const auto moved = both.scene.program.session.commit(both.scene.program.evaluate(1.0f));
    CHECK(moved.state->hidden_from_camera.size() == 1 && mesh_of(*moved.state, 0).positions[2] == vec3(1, 2, 0));
}

}  // namespace

// Every part, or only those that are named.
int main(int argc, char** argv) {
    directory = std::filesystem::temp_directory_path() / ("sora_studio_" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    const std::pair<std::string, void (*)()> parts[] = {
        {"tone", standard_tone_map}, {"hidden", hidden_lamps}, {"gradients", gradients}, {"vanish", things_that_vanish},
        {"morph", morph_targets}, {"visibility", visibility}, {"files", scene_files},
        {"materials", animated_materials}, {"fades", fades}, {"layers", layers},
    };
    for (const auto& [name, run] : parts)
        if (argc == 1 || std::find(argv + 1, argv + argc, name) != argv + argc) run();
    std::filesystem::remove_all(directory);
    return test::finish();
}
