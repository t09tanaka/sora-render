// The sensor gate and the cinema lens of the camera, and the film development of the displayed image.
#include <cmath>

#include <filesystem>
#include <fstream>

#include "hal/look.hpp"
#include "sora/shared/film.h"
#include "sora/shared/tonemap.h"
#include "test_util.hpp"

using namespace sora;

namespace {

scene::Camera looking_down_z(float vfov_deg) {
    scene::Camera camera;
    camera.vfov_deg = vfov_deg;
    return camera;
}

float vfov_of(float sensor_mm, float focal_mm) {
    return 2.0f * std::atan(0.5f * sensor_mm / focal_mm) * 180.0f / kPi;
}

// --- Sensor gate ------------------------------------------------------------------------------------

void test_sensor_gate() {
    // Full frame is the default and the radius is, to the bit, that of 12 mm of half a picture height.
    scene::Camera photo;
    photo.f_stop = 2.0f;
    CHECK(photo.sensor_height_mm == 24.0f);
    CHECK(scene::camera_lens(photo).radius == 0.012f / std::tan(photo.vfov_deg * kPi / 360.0f) / 4.0f);

    // The same field of view and f-number on both gates: the lens of Super 35 is 14/24 as long, and so is its opening.
    scene::Camera full = looking_down_z(vfov_of(24.0f, 50.0f));
    full.f_stop = 2.0f;
    scene::Camera super35 = full;
    super35.sensor_height_mm = 14.0f;
    const float a = scene::camera_lens(full).radius, b = scene::camera_lens(super35).radius;
    CHECK(std::abs(a - 0.0125f) < 1e-7f);
    CHECK(std::abs(b / a - 14.0f / 24.0f) < 1e-6f);

    // A focal length decides the field of view, and the opening is exactly f / 2N.
    super35.focal_length_mm = 50.0f;
    CHECK(scene::camera_lens(super35).radius == 50.0f / 1000.0f / 4.0f);
    CHECK(std::abs(length(scene::camera_basis(super35, 100, 100).up) - 0.14f) < 1e-6f);

    // The disk of a point of light behind the plane of focus, in parts of the picture height:
    // radius * (1 / focus - 1 / distance) / (2 tan(vfov / 2)). With the same view it grows with the sensor.
    const auto disk = [](const scene::Camera& c) {
        const Lens lens = scene::camera_lens(c);
        return lens.radius * (1.0f / lens.focus_distance - 1.0f / 20.0f) /
               (2.0f * length(scene::camera_basis(c, 100, 100).up));
    };
    scene::Camera narrow_full = looking_down_z(vfov_of(14.0f, 50.0f));
    narrow_full.f_stop = 2.0f;
    CHECK(std::abs(disk(super35) / disk(narrow_full) - 14.0f / 24.0f) < 1e-5f);

    scene::Camera bad;
    bad.sensor_height_mm = 0.0f;
    CHECK(test::throws([&] { scene::validate(bad); }));
    bad = {};
    bad.focal_length_mm = -1.0f;
    CHECK(test::throws([&] { scene::validate(bad); }));
    // So small that squares vanish in single precision, which used to give a black picture without a word.
    for (float tiny : {1e-30f, 1e-20f, 1e-4f}) {
        bad = {};
        bad.sensor_height_mm = tiny;
        CHECK(test::throws([&] { scene::validate(bad); }));
        bad = {};
        bad.focal_length_mm = tiny;
        CHECK(test::throws([&] { scene::validate(bad); }));
        bad = {};
        bad.vfov_deg = tiny * 1e-4f;
        CHECK(test::throws([&] { scene::validate(bad); }));
    }
    scene::Camera extreme;
    extreme.sensor_height_mm = 1e-3f;
    extreme.focal_length_mm = 1000.0f;
    scene::validate(extreme);
}

// --- Film development -------------------------------------------------------------------------------

constexpr u32 kStocks[] = {kFilmNeutral, kFilmVision500T, kFilmVision250D, kFilmBleachBypass, kFilmLog, kFilmLogAwg3};

bool displayable(Vec3 c) {
    for (float v : {c.x, c.y, c.z})
        if (!(v >= 0.0f && v <= 1.0f)) return false;
    return true;
}

float saturation_of(Vec3 c) { return max_component(c) - std::min({c.x, c.y, c.z}); }

void test_film_curves() {
    // Off is AgX, to the bit.
    for (Vec3 c : {vec3(0.0f), vec3(0.18f, 0.5f, 2.0f), vec3(100.0f)})
        CHECK(display_transform(kFilmOff, c, 1.5f) == tonemap_agx(c, 1.5f));

    for (u32 stock : kStocks) {
        Vec3 last = vec3(0.0f);
        bool monotonic = true;
        for (int i = 0; i <= 4000; ++i) {
            const float x = i == 0 ? 0.0f : std::pow(2.0f, -20.0f + 34.0f * static_cast<float>(i) / 4000.0f);
            const Vec3 d = display_transform(stock, vec3(x), 1.0f);
            monotonic &= d.x >= last.x - 1e-6f && d.y >= last.y - 1e-6f && d.z >= last.z - 1e-6f;
            CHECK(displayable(d));
            last = d;
        }
        CHECK(monotonic);
        if (stock == kFilmLog || stock == kFilmLogAwg3) continue;
        // Black is black, white rolls off to white and 18% grey stays near the middle.
        CHECK(max_component(display_transform(stock, vec3(0.0f), 1.0f)) < 0.004f);
        CHECK(std::min({last.x, last.y, last.z}) > 0.98f);
        const Vec3 grey = display_transform(stock, vec3(0.18f), 1.0f);
        CHECK(std::abs(grey.x - 0.461f) < 0.002f && saturation_of(grey) < 1e-5f);
        // Exposure is a factor on the light.
        CHECK(display_transform(stock, vec3(0.09f), 2.0f) == grey);
    }
    // ARRI LogC (EI 800): 18% grey at 0.391.
    CHECK(std::abs(display_transform(kFilmLog, vec3(0.18f), 1.0f).y - 0.391f) < 0.001f);

    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (u32 stock : kStocks)
        for (Vec3 c : {vec3(nan), vec3(inf), vec3(-inf), vec3(-1.0f, nan, inf), vec3(1e38f, 0.0f, 0.0f)})
            CHECK(displayable(display_transform(stock, c, 4.0f)));

    // Stocks differ: the neutral one keeps greys grey, the tungsten one has cool shadows and warm highlights.
    for (float x : {0.01f, 4.0f}) CHECK(saturation_of(display_transform(kFilmNeutral, vec3(x), 1.0f)) < 1e-5f);
    const Vec3 shadow = display_transform(kFilmVision500T, vec3(0.02f), 1.0f);
    const Vec3 light = display_transform(kFilmVision500T, vec3(2.0f), 1.0f);
    CHECK(shadow.z > shadow.x && light.x > light.z);
    const Vec3 red = vec3(0.5f, 0.1f, 0.08f);
    CHECK(saturation_of(display_transform(kFilmBleachBypass, red, 1.0f)) <
          0.7f * saturation_of(display_transform(kFilmNeutral, red, 1.0f)));
}

// The GPU develops its linear image as the CPU does, with a LUT and grain after the film, and leaves the linear
// image alone.
void test_film_on_gpu(hal::RenderBackend& metal, hal::RenderBackend& cpu) {
    scene::Program program = scene::make_builtin_scene("multilight");
    metal.upload_snapshot(program.session.current());
    cpu.upload_snapshot(program.session.current());
    const CameraBasis camera = scene::camera_basis(program.session.current().state->camera, 161, 91);
    auto lut = std::make_shared<hal::Lut3d>();
    lut->size = 2;
    for (int i = 0; i < 8; ++i) lut->table.push_back(vec3(i & 1 ? 0.9f : 0.1f, i & 2 ? 1.0f : 0.0f, i & 4 ? 0.8f : 0.0f));

    hal::RenderConfig config;
    config.width = 161;
    config.height = 91;
    config.spp = 2;
    hal::RenderOutput plain;
    metal.render(config, plain);
    for (u32 stock : kStocks)
        for (bool optics : {false, true}) {
            config.look = {};
            config.look.film = stock;
            config.look.lut = lut;
            config.look.grain = 0.1f;
            if (optics) config.look.halation = 0.3f, config.look.vignette = 0.3f;
            for (hal::RenderBackend* backend : {&metal, &cpu}) {
                hal::RenderOutput out;
                backend->render(config, out);
                if (backend == &metal) CHECK(out.linear == plain.linear);
                const std::vector<Vec3> seen = hal::has_optics(config.look)
                                                   ? hal::apply_optics(config.look, out.linear, 161, 91, camera)
                                                   : std::vector<Vec3>(out.linear.begin(), out.linear.end());
                int worst = 0;
                for (std::uint32_t i = 0; i < 161 * 91; ++i) {
                    const Vec3 d = hal::apply_look(config.look, display_transform(stock, seen[i], 1.0f), config.seed,
                                                   i % 161, i / 161, 91);
                    const float a[] = {d.x, d.y, d.z};
                    for (std::size_t c = 0; c < 3; ++c)
                        worst = std::max(worst,
                                         std::abs(static_cast<int>(quantize_unorm8(a[c])) - out.rgba8[i * 4 + c]));
                }
                CHECK(worst <= 1);
                CHECK(out.stats.nan_count + out.stats.inf_count == 0);
            }
        }
    config.look = {};
    config.look.film = 99;
    hal::RenderOutput out;
    CHECK(test::throws([&] { metal.render(config, out); }));
}

// --- Cinema lens ------------------------------------------------------------------------------------

void test_neutral_lens() {
    const scene::Camera camera{{1, 2, 3}, {0, 1, -2}, {0, 1, 0}, 35.0f};
    const CameraBasis basis = scene::camera_basis(camera, 64, 48);
    const LensOptics optics = scene::camera_optics(camera);
    CHECK(optics.oval == 0.0f && optics.catseye == 0.0f && optics.k1 == 0.0f && optics.k2 == 0.0f);
    const Lens lens{0.3f, 4.0f, 0u, 0u};
    for (float x : {0.5f, 17.25f, 63.5f}) {
        const Vec3 d = camera_direction(basis, x, 40.5f, 64, 48);
        CHECK(distorted_direction(basis, optics, x, 40.5f, 64, 48) == d);
        const LensRay a = thin_lens_ray(basis, lens, d, Sample2{0.2f, 0.9f});
        const LensRay b = thin_lens_ray(basis, lens, optics, d, Sample2{0.2f, 0.9f});
        CHECK(a.origin == b.origin && a.direction == b.direction);
    }
    CHECK(scene::handheld_camera(camera, 0.0f, 11).target == camera.target);
    CHECK(scene::handheld_camera(camera, 0.0f, 11).up == camera.up);
}

void test_aperture_shape() {
    LensOptics oval{1.0f, 0.0f, 0.0f, 0.0f};  // a squeeze of two
    LensOptics eye{0.0f, 1.0f, 0.0f, 0.0f};
    const float ex = 0.6f, ey = 0.8f;  // towards a corner
    float widest = 0, highest = 0, along = 0, across = 0;
    for (int i = 0; i <= 100; ++i)
        for (int j = 0; j <= 100; ++j) {
            const Sample2 u{std::min(i / 100.0f, 0.99999994f), std::min(j / 100.0f, 0.99999994f)};
            const Sample2 round = sample_aperture(u, 0u);
            const Sample2 squeezed = shape_aperture(oval, round, ex, ey);
            widest = std::max(widest, std::abs(squeezed.x));
            highest = std::max(highest, std::abs(squeezed.y));
            const Sample2 middle = shape_aperture(eye, round, 0.0f, 0.0f);
            CHECK(middle.x == round.x && middle.y == round.y);
            // In the corner what is left is where two disks overlap.
            const Sample2 cut = shape_aperture(eye, round, ex, ey);
            CHECK(std::hypot(cut.x + 0.5f * ex, cut.y + 0.5f * ey) <= 1.00001f);
            CHECK(std::hypot(cut.x - 0.5f * ex, cut.y - 0.5f * ey) <= 1.00001f);
            along = std::max(along, std::abs(cut.x * ex + cut.y * ey));
            across = std::max(across, std::abs(cut.y * ex - cut.x * ey));
        }
    CHECK(std::abs(widest - 0.5f) < 1e-4f && std::abs(highest - 1.0f) < 1e-4f);
    CHECK(std::abs(along - 0.5f) < 1e-3f && std::abs(across - std::sqrt(0.75f)) < 1e-3f);
}

void test_distortion() {
    const CameraBasis basis = scene::camera_basis(scene::Camera{}, 160, 90);
    const float diagonal = std::hypot(length(basis.right), length(basis.up));
    // Distance from the axis on the plane at depth one, as a part of that of the corners.
    const auto radius = [&](Vec3 d) {
        const float depth = dot(d, basis.forward);
        return std::hypot(dot(d, basis.right) / length(basis.right), dot(d, basis.up) / length(basis.up)) / depth /
               diagonal;
    };
    for (auto [k1, k2] : {std::pair{-0.06f, 0.0f}, {0.1f, 0.02f}, {-0.2f, 0.05f}}) {
        const LensOptics optics{0.0f, 0.0f, k1, k2};
        for (float x : {0.0f, 20.0f, 79.0f, 160.0f}) {
            const float seen = radius(camera_direction(basis, x, 3.0f, 160, 90));
            const float r = radius(distorted_direction(basis, optics, x, 3.0f, 160, 90));
            CHECK(std::abs(r * (1.0f + k1 * r * r + k2 * r * r * r * r) - seen) < 1e-5f);
        }
    }
    // Barrel: the corner of the picture shows what lies further out.
    const LensOptics barrel{0.0f, 0.0f, -0.06f, 0.0f};
    CHECK(radius(distorted_direction(basis, barrel, 0.0f, 0.0f, 160, 90)) > 1.05f);
    CHECK(distorted_direction(basis, barrel, 80.0f, 45.0f, 160, 90) == basis.forward);
}

// Whatever validate() lets through has a ray for every pixel, out to the corners.
void test_accepted_distortion_has_a_solution() {
    int accepted = 0;
    float worst = 0;
    for (int i = -30; i <= 30; ++i)
        for (int j = -10; j <= 10; ++j) {
            scene::Camera camera;
            camera.distortion_k1 = 0.01f * static_cast<float>(i);
            camera.distortion_k2 = 0.01f * static_cast<float>(j);
            if (test::throws([&] { scene::validate(camera); })) continue;
            ++accepted;
            const CameraBasis basis = scene::camera_basis(camera, 160, 90);
            const LensOptics optics = scene::camera_optics(camera);
            for (float t : {0.0f, 0.02f, 0.25f, 0.5f, 0.75f}) {
                const Vec3 d = distorted_direction(basis, optics, 160 * t, 90 * t, 160, 90);
                const float u = 2 * t - 1, depth = dot(d, basis.forward);
                const float tx = length(basis.right), ty = length(basis.up);
                const float r = std::hypot(dot(d, basis.right) / tx, dot(d, basis.up) / ty) / depth /
                                std::hypot(tx, ty);
                const float r2 = r * r;
                worst = std::max(worst, std::abs(r * (1 + optics.k1 * r2 + optics.k2 * r2 * r2) - std::abs(u)));
            }
        }
    CHECK(accepted > 500);
    CHECK(worst < 1e-4f);
}

void test_breathing_and_handheld() {
    scene::Camera camera;
    camera.focal_length_mm = 50.0f;
    camera.f_stop = 2.0f;
    camera.focus_distance = 1.0f;
    const float plain = length(scene::camera_basis(camera, 10, 10).up);
    const float radius = scene::camera_lens(camera).radius;
    camera.breathing = 1.0f;  // as a lens that focuses by moving as a whole: 1 + f / (d - f)
    CHECK(std::abs(length(scene::camera_basis(camera, 10, 10).up) - plain * 0.95f) < 1e-6f);
    CHECK(scene::camera_lens(camera).radius == radius);

    const scene::Camera still;
    const auto angle = [&](const scene::Camera& c) {
        return std::acos(std::min(1.0f, dot(normalize(c.target - c.position), normalize(still.target - still.position))));
    };
    float largest = 0, step = 0;
    scene::Camera previous = scene::handheld_camera(still, 1.0f, 0);
    for (std::uint32_t frame = 1; frame < 240; ++frame) {
        const scene::Camera shaken = scene::handheld_camera(still, 1.0f, frame);
        CHECK(shaken.target == scene::handheld_camera(still, 1.0f, frame).target);
        CHECK(shaken.position == still.position);
        CHECK(std::abs(length(shaken.target - shaken.position) - 5.0f) < 1e-5f);
        largest = std::max(largest, angle(shaken));
        step = std::max(step, length(shaken.target - previous.target));
        previous = shaken;
    }
    CHECK(largest > 0.001f && largest < 1.0f * kPi / 180.0f);
    CHECK(step > 0.0f && step < 5.0f * 0.25f * kPi / 180.0f);  // smooth at 24 frames per second

    for (auto set : {+[](scene::Camera& c) { c.anamorphic_squeeze = 0.5f; }, +[](scene::Camera& c) { c.catseye = 1.5f; },
                     +[](scene::Camera& c) { c.distortion_k1 = -0.5f; }, +[](scene::Camera& c) { c.breathing = 2.0f; },
                     +[](scene::Camera& c) { c.distortion_k2 = NAN; }}) {
        scene::Camera bad;
        set(bad);
        CHECK(test::throws([&] { scene::validate(bad); }));
    }
}

void test_lens_on_gpu(hal::RenderBackend& metal, hal::RenderBackend& cpu) {
    scene::Program program = scene::make_builtin_scene("multilight");
    const scene::Camera base = program.session.current().state->camera;
    const auto render = [&](hal::RenderBackend& backend, const scene::Camera& camera, hal::RenderMode mode) {
        scene::SceneDelta delta;
        delta.set_camera(camera);
        backend.upload_snapshot(program.session.commit(delta));
        hal::RenderConfig config;
        config.mode = mode;
        config.width = 96;
        config.height = 64;
        config.spp = mode == hal::RenderMode::kFast ? 1 : 32;
        hal::RenderOutput out;
        backend.render(config, out);
        CHECK(out.stats.nan_count + out.stats.inf_count == 0);
        return out;
    };
    scene::Camera open = base;
    open.f_stop = 0.5f;
    open.focus_distance = 0.5f * length(base.target - base.position);
    scene::Camera cinema = open;
    cinema.anamorphic_squeeze = 2.0f;
    cinema.catseye = 0.8f;
    cinema.distortion_k1 = -0.1f;
    cinema.distortion_k2 = 0.01f;
    const auto plain = render(metal, open, hal::RenderMode::kPathTrace);
    const auto gpu = render(metal, cinema, hal::RenderMode::kPathTrace);
    const auto host = render(cpu, cinema, hal::RenderMode::kPathTrace);
    CHECK(!(gpu.linear == plain.linear));
    double difference = 0;
    for (std::size_t i = 0; i < gpu.linear.size(); ++i) difference += std::abs(gpu.linear[i].y - host.linear[i].y);
    difference /= static_cast<double>(gpu.linear.size());
    std::printf("cinema lens on the GPU and the CPU: %.2g apart on average\n", difference);
    CHECK(difference < 0.01 * plain.stats.mean_luminance);

    // The fast mode is a plain pinhole: it leaves the distortion out.
    scene::Camera bent = base;
    bent.distortion_k1 = -0.1f;
    const auto straight = render(metal, base, hal::RenderMode::kFast);
    CHECK(render(metal, bent, hal::RenderMode::kFast).linear == straight.linear);
}

void test_shot_lens() {
    const std::string path = (std::filesystem::temp_directory_path() / "sora_lens_shot.json").string();
    std::ofstream(path) << R"({"camera": {"sensor_height_mm": 14, "focal_length_mm": 50, "anamorphic_squeeze": 2,
        "catseye": 0.4, "distortion_k1": -0.02, "distortion_k2": 0.005, "breathing": 0.5}})";
    const io::LensProfile p = io::load_shot(path).lens;
    CHECK(p.sensor_height_mm == 14.0f && p.focal_length_mm == 50.0f && p.anamorphic_squeeze == 2.0f);
    CHECK(p.catseye == 0.4f && p.distortion_k1 == -0.02f && p.distortion_k2 == 0.005f && p.breathing == 0.5f);
    std::ofstream(path) << R"({"camera": {"vfov_deg": 30, "focal_length_mm": 50}})";
    CHECK(test::throws([&] { io::load_shot(path); }));
}

void test_lens_profile() {
    const std::string path = (std::filesystem::temp_directory_path() / "sora_lens_profile.json").string();
    std::ofstream(path) << R"({"name": "test", "comment": "uncalibrated", "sensor_height_mm": 14, "focal_length_mm": 50,
        "f_stop": 2.0, "focus_distance": 3, "aperture_blades": 9, "anamorphic_squeeze": 2, "catseye": 0.4,
        "distortion_k1": -0.02, "distortion_k2": 0.005, "breathing": 0.5, "handheld": 0.25})";
    const io::LensProfile p = io::load_lens_profile(path);
    CHECK(p.sensor_height_mm == 14.0f && p.focal_length_mm == 50.0f && p.f_stop == 2.0f && p.focus_distance == 3.0f);
    CHECK(p.aperture_blades == 9u && p.anamorphic_squeeze == 2.0f && p.catseye == 0.4f && p.breathing == 0.5f);
    CHECK(p.distortion_k1 == -0.02f && p.distortion_k2 == 0.005f && p.handheld == 0.25f);
    std::ofstream(path) << R"({"focal_lenght_mm": 50})";
    CHECK(test::throws([&] { io::load_lens_profile(path); }));
    for (const auto& entry : std::filesystem::directory_iterator(std::string(SORA_EXAMPLES) + "/lenses")) {
        const io::LensProfile shipped = io::load_lens_profile(entry.path().string());
        CHECK(shipped.focal_length_mm && shipped.sensor_height_mm);
    }
}

}  // namespace

int main() {
    test_sensor_gate();
    test_film_curves();
    test_neutral_lens();
    test_aperture_shape();
    test_distortion();
    test_accepted_distortion_has_a_solution();
    test_breathing_and_handheld();
    test_lens_profile();
    test_shot_lens();
    auto metal = hal::make_metal_backend();
    auto cpu = hal::make_cpu_backend();
    test_film_on_gpu(*metal, *cpu);
    test_lens_on_gpu(*metal, *cpu);
    return test::finish();
}
