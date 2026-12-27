// The sensor gate and the cinema lens of the camera, and the film development of the displayed image.
#include <cmath>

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
}

// --- Film development -------------------------------------------------------------------------------

constexpr u32 kStocks[] = {kFilmNeutral, kFilmVision500T, kFilmVision250D, kFilmBleachBypass, kFilmLog};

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
        if (stock == kFilmLog) continue;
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

}  // namespace

int main() {
    test_sensor_gate();
    test_film_curves();
    auto metal = hal::make_metal_backend();
    auto cpu = hal::make_cpu_backend();
    test_film_on_gpu(*metal, *cpu);
    return test::finish();
}
