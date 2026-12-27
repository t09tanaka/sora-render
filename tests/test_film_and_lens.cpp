// The sensor gate and the cinema lens of the camera, and the film development of the displayed image.
#include <cmath>

#include "hal/look.hpp"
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

}  // namespace

int main() {
    test_sensor_gate();
    return test::finish();
}
