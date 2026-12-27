// The sun, spots and normal maps look the same in the fast mode as in the path tracing mode: the same light overall and
// in every part of the image, with its shadows, also after the sun or a lamp has changed in the middle of a sequence.
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "test_util.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

constexpr std::uint32_t kWidth = 256, kHeight = 144;
constexpr int kGrid = 4;

hal::RenderConfig settings(hal::RenderMode mode, std::uint32_t spp) {
    hal::RenderConfig c;
    c.width = kWidth;
    c.height = kHeight;
    c.mode = mode;
    c.spp = spp;
    return c;
}

struct Tiles {
    double mean = 0;
    std::array<double, kGrid * kGrid> part{};
};

Tiles tiles(const test::Image& image) {
    Tiles t;
    for (int y = 0; y < kGrid; ++y)
        for (int x = 0; x < kGrid; ++x) {
            const auto part = test::region_mean(kWidth, x * static_cast<int>(kWidth) / kGrid,
                                                (x + 1) * static_cast<int>(kWidth) / kGrid,
                                                y * static_cast<int>(kHeight) / kGrid,
                                                (y + 1) * static_cast<int>(kHeight) / kGrid, 3);
            t.part[static_cast<std::size_t>(y * kGrid + x)] = part(image);
            t.mean += part(image) / (kGrid * kGrid);
        }
    return t;
}

void add(test::Image& sum, const hal::RenderOutput& out, int count) {
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0);
    const test::Image image = test::to_image(out);
    sum.resize(image.size());
    for (std::size_t i = 0; i < image.size(); ++i) sum[i] += image[i] / count;
}

test::Image reference(hal::RenderBackend& backend) {
    test::Image sum;
    for (int k = 0; k < 4; ++k) {
        auto config = settings(hal::RenderMode::kPathTrace, 256);
        config.seed = 100 + static_cast<std::uint32_t>(k);
        hal::RenderOutput out;
        backend.render(config, out);
        add(sum, out, 4);
    }
    return sum;
}

// Independent frames with all the defaults of a preview: reuse and denoiser.
test::Image preview(hal::RenderBackend& backend) {
    test::Image sum;
    for (int k = 0; k < 8; ++k) {
        auto config = settings(hal::RenderMode::kFast, 4);
        config.seed = 500 + static_cast<std::uint32_t>(k);
        hal::RenderOutput out;
        backend.render(config, out);
        add(sum, out, 8);
    }
    return sum;
}

// Largest difference of a tile, relative to what the tile shows, or to a tenth of the image where that is very dark.
double worst_tile(const Tiles& a, const Tiles& b) {
    double worst = 0;
    for (std::size_t i = 0; i < a.part.size(); ++i)
        worst = std::max(worst, std::abs(a.part[i] - b.part[i]) / std::max(b.part[i], 0.1 * b.mean));
    return worst;
}

void compare(const std::string& label, const test::Image& fast, const test::Image& pt, double mean_limit,
             double tile_limit) {
    const Tiles a = tiles(fast), b = tiles(pt);
    const double mean = std::abs(a.mean / b.mean - 1), tile = worst_tile(a, b);
    std::printf("  %-44s mean %.5f vs %.5f  diff %.2f%%  worst tile %.2f%%\n", label.c_str(), a.mean, b.mean,
                100 * mean, 100 * tile);
    CHECK(mean <= mean_limit);
    CHECK(tile <= tile_limit);
}

void check_scene(const std::string& label, const Snapshot& snapshot, double mean_limit = 0.01,
                 double tile_limit = 0.03) {
    auto fast = hal::make_metal_backend(), pt = hal::make_metal_backend();
    fast->upload_snapshot(snapshot);
    pt->upload_snapshot(snapshot);
    compare(label, preview(*fast), reference(*pt), mean_limit, tile_limit);
}

void test_example() {
    std::printf("examples/sun_and_spots.json\n");
    const std::string path = std::string(SORA_EXAMPLES) + "/sun_and_spots.json";
    const Snapshot s = io::load_scene(path).session.current();
    // One box of it is painted with a coat, which the fast mode still leaves out; it has nothing else that it would.
    const auto dropped =
        hal::dropped_features(settings(hal::RenderMode::kFast, 1), *s.state, s.state->camera, false);
    CHECK(dropped.size() == 1 && std::string(dropped[0].feature) == "layers");
    check_scene("sun, gobo and curve", s, 0.01, 0.05);
    // Without the coat every part of the image has to agree. The scene names no files, so a copy works anywhere.
    std::ifstream in(path);
    std::string text{std::istreambuf_iterator<char>(in), {}};
    const std::string coat = ", \"clearcoat\": 1, \"clearcoat_roughness\": 0.35";
    const std::size_t at = text.find(coat);
    CHECK(at != std::string::npos);
    if (at == std::string::npos) return;
    const std::string bare = (std::filesystem::temp_directory_path() / "sora_sun_and_spots_bare.json").string();
    std::ofstream(bare) << text.erase(at, coat.size());
    check_scene("the same without the coat", io::load_scene(bare).session.current(), 0.01, 0.02);
    std::filesystem::remove(bare);
}

// A floor of waves under a low sun, or under a small lamp, seen from above.
struct Waves {
    SceneSession session;
    Handle<MaterialDesc> floor, lamp;
    MaterialDesc bumpy;

    Waves(bool mapped, bool sun, bool lit_by_lamp) {
        SceneDelta delta;
        const auto quad = session.reserve_mesh();
        Mesh mesh = make_quad();
        mesh.uvs = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
        delta.set_mesh(quad, mesh);
        TextureDesc heights{64, 64, std::vector<float>(64 * 64 * 4, 1.0f), {}};
        for (std::uint32_t y = 0; y < 64; ++y)
            for (std::uint32_t x = 0; x < 64; ++x)
                heights.linear[(y * 64 + x) * 4] = 0.5f + 0.5f * std::sin(static_cast<float>(x) * kPi / 8) *
                                                              std::sin(static_cast<float>(y) * kPi / 8);
        const auto map = session.reserve_texture();
        delta.set_texture(map, normals_from_height(heights, 3.0f));
        floor = session.reserve_material();
        bumpy = make_material({0.6f, 0.55f, 0.5f}, 0.6f, 0.0f);
        if (mapped) bumpy.normal_tex = map.index;
        delta.set_material(floor, bumpy);
        delta.set_instance(session.reserve_instance(), {quad, floor, still(scaling({3, 1, 3}))});
        lamp = session.reserve_material();
        delta.set_material(lamp, make_emitter(lit_by_lamp ? vec3(60.0f) : vec3(0.0f)));
        if (lit_by_lamp)
            delta.set_instance(session.reserve_instance(),
                               {quad, lamp, still(translation({-2, 1.2f, 0}) * rotation_x(kPi) * scaling({0.2f, 1, 0.2f}))});
        if (sun) delta.set_sun({{-1, 0.5f, -0.3f}, 0.53f, vec3(40000.0f), true});
        delta.set_environment({0.05f, 0.07f, 0.1f});
        delta.set_camera({{0, 4, 3.5f}, {0, 0, 0}, {0, 1, 0}, 36.0f});
        session.commit(delta);
    }
};

void test_normal_maps() {
    std::printf("normal maps\n");
    for (bool sun : {true, false}) {
        const std::string light = sun ? "sun" : "lamp";
        Waves mapped(true, sun, !sun), flat(false, sun, !sun);
        check_scene("waves in the light of the " + light, mapped.session.current(), 0.01, 0.03);
        // The test would pass by itself if the waves made no difference.
        auto pt = hal::make_metal_backend(), other = hal::make_metal_backend();
        pt->upload_snapshot(mapped.session.current());
        other->upload_snapshot(flat.session.current());
        const test::Image with = reference(*pt), without = reference(*other);
        // Down to single pixels: the shading itself has to be there, not only its mean.
        auto fast = hal::make_metal_backend();
        fast->upload_snapshot(mapped.session.current());
        const test::Image quick = preview(*fast);
        double near = 0, far = 0;
        for (std::size_t i = 0; i < with.size(); ++i) {
            near += std::abs(quick[i] - with[i]);
            far += std::abs(without[i] - with[i]);
        }
        std::printf("  per pixel: fast is %.3f as far from the waves as a flat floor\n", near / far);
        CHECK(near < 0.35 * far);
    }
}

// The camera looks at a sun that is a few pixels wide, over a floor that it lights.
void test_sun_in_view() {
    std::printf("the sun in view\n");
    SceneSession session;
    SceneDelta delta;
    const auto quad = session.reserve_mesh();
    delta.set_mesh(quad, make_quad());
    const auto floor = session.reserve_material();
    delta.set_material(floor, make_material({0.4f, 0.4f, 0.4f}, 0.3f, 0.0f));
    delta.set_instance(session.reserve_instance(), {quad, floor, still(scaling({50, 1, 50}))});
    delta.set_sun({{0, 0.12f, -1}, 0.53f, vec3(3000.0f), true});
    delta.set_environment({0.1f, 0.1f, 0.1f});
    delta.set_camera({{0, 1, 0}, {0, 1.05f, -1}, {0, 1, 0}, 20.0f});
    session.commit(delta);
    check_scene("disc and glint", session.current(), 0.01, 0.05);
}

// A lamp behind a cone, seen itself, in fog.
void test_spot_in_fog() {
    std::printf("a spot in fog\n");
    SceneSession session;
    SceneDelta delta;
    const auto quad = session.reserve_mesh();
    delta.set_mesh(quad, make_quad());
    const auto floor = session.reserve_material();
    delta.set_material(floor, make_material({0.5f, 0.5f, 0.5f}, 0.8f, 0.0f));
    delta.set_instance(session.reserve_instance(), {quad, floor, still(scaling({8, 1, 8}))});
    const auto lamp = session.reserve_material();
    delta.set_material(lamp, make_emitter(vec3(80.0f)));
    delta.set_spot(lamp, {.beam_angle_deg = 30, .falloff_angle_deg = 90});
    delta.set_instance(session.reserve_instance(),
                       {quad, lamp, still(translation({0, 1.6f, -1}) * rotation_x(kPi - 0.9f) * scaling({0.2f, 1, 0.2f}))});
    Fog fog{};
    fog.density = 0.08f;
    fog.scatter_albedo = vec3(0.8f);
    delta.set_fog(fog);
    delta.set_camera({{0, 1.5f, 4}, {0, 0.8f, -1}, {0, 1, 0}, 45.0f});
    session.commit(delta);
    check_scene("cone, seen and in fog", session.current(), 0.02, 0.06);
}

// Something that moves within the shutter takes the other build of the kernels, and fog dims the sun.
void test_motion_and_fog() {
    std::printf("the sun on a moving scene, and in fog\n");
    for (bool in_fog : {false, true}) {
        Waves waves(true, true, true);
        SceneDelta delta;
        const auto quad = waves.session.reserve_mesh();
        delta.set_mesh(quad, make_quad());
        const auto dull = waves.session.reserve_material();
        delta.set_material(dull, make_material(vec3(0.3f), 0.9f, 0.0f));
        const Affine size = scaling({0.8f, 1, 0.8f});
        const Vec3 way = in_fog ? vec3(0.0f) : vec3(0.6f, 0, 0);
        delta.set_instance(waves.session.reserve_instance(),
                           {quad, dull, {translation({0, 0.7f, 0}) * size, translation(vec3(0, 0.7f, 0) + way) * size}});
        if (in_fog) {
            Fog fog{};
            fog.density = 0.05f;
            fog.scatter_albedo = vec3(0.8f);
            delta.set_fog(fog);
        }
        check_scene(in_fog ? "waves in fog" : "waves under a moving board", waves.session.commit(delta), 0.02, 0.08);
    }
}

// Reuse and history must not hold on to the sun or the cones of earlier frames.
void test_changes() {
    std::printf("changes within a sequence\n");
    for (bool change_sun : {true, false}) {
        Waves waves(true, true, true);
        auto fast = hal::make_metal_backend(), pt = hal::make_metal_backend();
        const auto run = [&](int first, int frames) {
            hal::RenderOutput out;
            for (int k = first; k < first + frames; ++k) {
                auto config = settings(hal::RenderMode::kFast, 4);
                config.seed = 900 + static_cast<std::uint32_t>(k);
                config.continues = k > 0;
                fast->render(config, out);
            }
            return test::to_image(out);
        };
        fast->upload_snapshot(waves.session.current());
        run(0, 12);
        SceneDelta delta;
        if (change_sun) delta.set_sun({{1, 0.7f, 0.2f}, 0.53f, vec3(25000.0f), true});
        else delta.set_spot(waves.lamp, {.beam_angle_deg = 20, .falloff_angle_deg = 60});
        const Snapshot after = waves.session.commit(delta);
        fast->upload_snapshot(after);
        pt->upload_snapshot(after);
        compare(change_sun ? "the sun moves and dims" : "the lamp gets a cone", run(12, 4), reference(*pt), 0.03, 0.1);
    }
}

}  // namespace

int main() {
    test_example();
    test_normal_maps();
    test_sun_in_view();
    test_spot_in_fog();
    test_motion_and_fog();
    test_changes();
    return test::finish();
}
