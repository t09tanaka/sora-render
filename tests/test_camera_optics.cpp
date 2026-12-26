// Camera optics: the thin lens (depth of field, bokeh), and the bloom, halation, vignetting and lateral chromatic
// aberration of the displayed image.
#include <filesystem>
#include <fstream>
#include <limits>

#include "core/scene_builder.hpp"
#include "hal/look.hpp"
#include "sora/shared/film.h"
#include "sora/shared/optics.h"
#include "sora/shared/tonemap.h"
#include "test_util.hpp"

using namespace sora;

namespace {

bool finite(std::span<const Vec3> image) {
    for (Vec3 c : image)
        if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z)) return false;
    return true;
}

// --- Lens -----------------------------------------------------------------------------------------

void test_aperture_samples() {
    for (u32 blades : {0u, 5u, 6u, 7u, 8u, 9u}) {
        double sx = 0, sy = 0, worst = 0;
        constexpr int kSide = 200;
        for (int i = 0; i <= kSide; ++i)
            for (int j = 0; j <= kSide; ++j) {
                const Sample2 u{std::min((float)i / kSide, 0.99999994f), std::min((float)j / kSide, 0.99999994f)};
                const Sample2 p = sample_aperture(u, blades);
                sx += p.x;
                sy += p.y;
                // Distance beyond the outline: the circle, or the sides of the polygon.
                double outside = std::hypot(p.x, p.y) - 1.0;
                if (blades > 0) {
                    outside = -1.0;
                    for (u32 k = 0; k < blades; ++k) {
                        const double a = 2.0 * kPi * (k + 0.5) / blades;
                        outside = std::max(outside, p.x * std::cos(a) + p.y * std::sin(a) - std::cos(kPi / blades));
                    }
                }
                worst = std::max(worst, outside);
            }
        const double n = (kSide + 1) * (kSide + 1);
        CHECK(worst < 1e-5);
        CHECK(std::abs(sx / n) < 0.01 && std::abs(sy / n) < 0.01);
    }
}

void test_lens_rays_meet_in_focus() {
    scene::Camera camera{{1, 2, 3}, {0, 1, -2}, {0, 1, 0}, 35.0f};
    camera.aperture_radius = 0.3f;
    camera.focus_distance = 4.0f;
    const CameraBasis basis = scene::camera_basis(camera, 64, 48);
    const Lens lens = scene::camera_lens(camera);
    const Vec3 pinhole = camera_direction(basis, 5.5f, 40.5f, 64, 48);
    const Vec3 focus = basis.position + pinhole * (lens.focus_distance / dot(pinhole, basis.forward));
    for (float u : {0.0f, 0.3f, 0.99999994f})
        for (float v : {0.0f, 0.7f, 0.99999994f}) {
            const LensRay ray = thin_lens_ray(basis, lens, pinhole, Sample2{u, v});
            CHECK(length(cross(focus - ray.origin, ray.direction)) < 1e-5f);
            CHECK(std::abs(dot(ray.origin - basis.position, basis.forward)) < 1e-6f);
            CHECK(length(ray.origin - basis.position) <= lens.radius * 1.00001f);
        }

    // f-number on 35 mm film: the focal length of a 40 degree vertical view is 12 mm / tan 20 degrees.
    scene::Camera photo;
    photo.f_stop = 2.0f;
    const float focal = 0.012f / std::tan(20.0f * kPi / 180.0f);
    CHECK(std::abs(scene::camera_lens(photo).radius - focal / 4.0f) < 1e-7f);
    CHECK(scene::camera_lens(photo).focus_distance == 5.0f);  // the target
    photo.aperture_blades = 4;
    CHECK(test::throws([&] { scene::validate(photo); }));
    photo.aperture_blades = 0;
    photo.aperture_radius = -1.0f;
    CHECK(test::throws([&] { scene::validate(photo); }));
}

// A glowing wall with an edge in the middle of the picture: at distance 4 in the upper half, at 12 in the lower one.
scene::Program edges(float aperture, std::uint32_t blades) {
    scene::Builder b;
    scene::MaterialDesc glow = scene::make_material(vec3(0.0f), 1.0f);
    glow.emission = vec3(0.5f);
    const auto material = b.material(glow);
    const auto wall = [&](float z, float low, float high) {
        const auto mesh = b.mesh({{{0, low, z}, {20, low, z}, {20, high, z}, {0, high, z}}, {}, {0, 1, 2, 0, 2, 3}});
        b.instance(mesh, material, scene::identity());
    };
    wall(-4.0f, 0.0f, 20.0f);
    wall(-12.0f, -20.0f, 0.0f);
    b.delta.set_environment(vec3(0.0f));
    scene::Camera camera{{0, 0, 0}, {0, 0, -4}, {0, 1, 0}, 40.0f};
    camera.aperture_radius = aperture;
    camera.aperture_blades = blades;
    b.delta.set_camera(camera);
    return b.finish();
}

// Pixels of a row that are neither dark nor fully lit.
int edge_width(const hal::RenderOutput& out, std::uint32_t row) {
    int width = 0;
    for (std::uint32_t x = 0; x < out.width; ++x) {
        const float v = out.linear[row * out.width + x].y;
        width += v > 0.025f && v < 0.475f;
    }
    return width;
}

void test_depth_of_field(hal::RenderBackend& metal, hal::RenderBackend& cpu) {
    hal::RenderConfig config;
    config.width = config.height = 96;
    config.spp = 64;
    config.max_bounces = 1;
    const std::uint32_t near_row = 24, far_row = 72;
    hal::RenderOutput pinhole;
    metal.upload_snapshot(edges(0.0f, 0).session.current());
    metal.render(config, pinhole);
    CHECK(edge_width(pinhole, near_row) <= 1 && edge_width(pinhole, far_row) <= 1);
    for (std::uint32_t blades : {0u, 6u}) {
        const scene::Program program = edges(0.5f, blades);
        metal.upload_snapshot(program.session.current());
        cpu.upload_snapshot(program.session.current());
        hal::RenderOutput gpu, host;
        metal.render(config, gpu);
        cpu.render(config, host);
        std::printf("edge width in pixels with %u blades: %d in focus, %d behind\n", blades, edge_width(gpu, near_row),
                    edge_width(gpu, far_row));
        CHECK(edge_width(gpu, near_row) <= 1);
        CHECK(edge_width(gpu, far_row) >= 5);
        CHECK(finite(gpu.linear) && finite(host.linear));
        CHECK(gpu.stats.nan_count + gpu.stats.inf_count + host.stats.nan_count + host.stats.inf_count == 0);
        double difference = 0;
        for (std::size_t i = 0; i < gpu.linear.size(); ++i)
            difference += std::abs(gpu.linear[i].y - host.linear[i].y);
        difference /= static_cast<double>(gpu.linear.size());
        std::printf("lens on the GPU and the CPU: %.2g apart on average\n", difference);
        CHECK(difference < 1e-3);
    }

    // A lens neither gains nor loses light: the white furnace stays white.
    scene::Program furnace = scene::make_builtin_scene("furnace");
    scene::Camera camera = furnace.session.current().state->camera;
    camera.aperture_radius = 0.2f;
    scene::SceneDelta delta;
    delta.set_camera(camera);
    metal.upload_snapshot(furnace.session.commit(delta));
    hal::RenderOutput white;
    metal.render(config, white);
    CHECK(std::abs(white.stats.mean_luminance - 1.0) < 0.005);

    // The fast mode rebuilds positions as seen through a pinhole.
    config.mode = hal::RenderMode::kFast;
    config.spp = 1;
    CHECK(test::throws([&] { metal.render(config, white); }));
}

// --- Optics of the picture ------------------------------------------------------------------------

constexpr std::uint32_t kW = 128, kH = 72;

std::vector<Vec3> spot() {
    std::vector<Vec3> image(kW * kH, vec3(0.0f));
    for (std::uint32_t y = 34; y < 38; ++y)
        for (std::uint32_t x = 62; x < 66; ++x) image[y * kW + x] = vec3(20.0f);
    return image;
}

Vec3 total(std::span<const Vec3> image) {
    Vec3 sum = vec3(0.0f);
    for (Vec3 c : image) sum = sum + c;
    return sum;
}

void test_glow() {
    const CameraBasis camera = scene::camera_basis({}, kW, kH);
    const std::vector<Vec3> image = spot();
    const Vec3 before = total(image);

    hal::Look look;
    look.bloom = 0.5f;
    const std::vector<Vec3> bloomed = hal::apply_optics(look, image, kW, kH, camera);
    const Vec3 beside = bloomed[36 * kW + 74];
    CHECK(finite(bloomed));
    CHECK(total(bloomed).y > before.y * 1.2f && total(bloomed).y < before.y * 1.6f);
    CHECK(beside.x > 0.0f && std::abs(beside.x - beside.z) <= 1e-6f * beside.x);  // white stays white

    look = {};
    look.halation = 0.5f;
    const std::vector<Vec3> halated = hal::apply_optics(look, image, kW, kH, camera);
    const Vec3 halo = halated[36 * kW + 74];
    CHECK(finite(halated));
    CHECK(total(halated).x > before.x * 1.1f);
    CHECK(halo.x > 2.0f * halo.y && halo.y > 2.0f * halo.z && halo.z >= 0.0f);

    // Nothing above the threshold, nothing changes.
    look.bloom = 0.5f;
    const std::vector<Vec3> dim(kW * kH, vec3(0.9f));
    CHECK(hal::apply_optics(look, dim, kW, kH, camera) == dim);

    // A bad pixel must not spread, and tiny pictures work.
    std::vector<Vec3> bad = image;
    bad[5] = vec3(std::numeric_limits<float>::quiet_NaN());
    bad[kW * kH - 7] = vec3(std::numeric_limits<float>::infinity());
    const std::vector<Vec3> contained = hal::apply_optics(look, bad, kW, kH, camera);
    CHECK(finite(std::span(contained).subspan(20 * kW, 30 * kW)));
    look.vignette = look.chromatic_aberration = 1.0f;
    for (auto [w, h] : {std::pair{1u, 1u}, {3u, 2u}, {17u, 1u}, {1u, 40u}}) {
        const std::vector<Vec3> small(std::size_t{w} * h, vec3(3.0f));
        CHECK(finite(hal::apply_optics(look, small, w, h, scene::camera_basis({}, w, h))));
    }
}

void test_lens_falloff() {
    const CameraBasis camera = scene::camera_basis({}, kW, kH);
    const std::vector<Vec3> flat(kW * kH, vec3(1.0f));
    hal::Look look;
    look.vignette = 1.0f;
    const std::vector<Vec3> dark = hal::apply_optics(look, flat, kW, kH, camera);
    const float u = (1.0f - 1.0f / kW) * length(camera.right), v = (1.0f - 1.0f / kH) * length(camera.up);
    const float cos2 = 1.0f / (1.0f + u * u + v * v);
    CHECK(dark[36 * kW + 64].y > 0.999f);
    CHECK(std::abs(dark[0].y - cos2 * cos2) < 1e-5f);

    look = {};
    look.chromatic_aberration = 1.0f;
    const std::vector<Vec3> same = hal::apply_optics(look, flat, kW, kH, camera);
    for (Vec3 c : same) CHECK(std::abs(c.x - 1.0f) < 1e-6f && std::abs(c.z - 1.0f) < 1e-6f);
    // A vertical edge near the left side: red and blue move apart, green stays.
    std::vector<Vec3> edge(kW * kH, vec3(0.0f));
    for (std::uint32_t y = 0; y < kH; ++y)
        for (std::uint32_t x = 8; x < kW; ++x) edge[y * kW + x] = vec3(1.0f);
    const std::vector<Vec3> fringed = hal::apply_optics(look, edge, kW, kH, camera);
    const Vec3 at = fringed[36 * kW + 7], in = fringed[36 * kW + 8];
    CHECK(at.y == 0.0f && in.y == 1.0f);
    CHECK(at.z != at.x || in.z != in.x);
}

// The GPU shows what apply_optics() makes of its linear image; the linear image itself stays as it was.
void test_optics_on_gpu(hal::RenderBackend& metal) {
    scene::Program program = scene::make_builtin_scene("multilight");
    metal.upload_snapshot(program.session.current());
    const CameraBasis camera = scene::camera_basis(program.session.current().state->camera, 321, 181);
    for (hal::RenderMode mode : {hal::RenderMode::kPathTrace, hal::RenderMode::kFast}) {
        hal::RenderConfig config;
        config.mode = mode;
        config.width = 321;
        config.height = 181;
        config.spp = 2;
        config.seed = 7;
        hal::RenderOutput plain, off, styled;
        metal.render(config, plain);
        config.look.bloom_threshold = 0.1f;  // without a strength it must not matter
        metal.render(config, off);
        CHECK(off.linear == plain.linear);
        CHECK(off.rgba8 == plain.rgba8);

        config.look.bloom = 0.3f;
        config.look.halation = 0.4f;
        config.look.vignette = 0.5f;
        config.look.chromatic_aberration = 0.8f;
        config.look.grain = 0.1f;
        metal.render(config, styled);
        CHECK(styled.linear == plain.linear);
        CHECK(styled.stats.mean_luminance == plain.stats.mean_luminance);

        const std::vector<Vec3> seen = hal::apply_optics(config.look, plain.linear, 321, 181, camera);
        CHECK(finite(seen));
        int worst = 0;
        std::size_t changed = 0;
        for (std::uint32_t i = 0; i < 321 * 181; ++i) {
            const Vec3 d = hal::apply_look(config.look, tonemap_agx(seen[i], 1.0f), config.seed, i % 321, i / 321, 181);
            const float a[] = {d.x, d.y, d.z};
            for (std::size_t c = 0; c < 3; ++c) {
                worst = std::max(worst, std::abs(static_cast<int>(quantize_unorm8(a[c])) - styled.rgba8[i * 4 + c]));
                changed += styled.rgba8[i * 4 + c] != plain.rgba8[i * 4 + c];
            }
        }
        std::printf("optics on the GPU and the CPU: %d of 255 apart at most\n", worst);
        CHECK(worst <= 1);
        CHECK(changed > 321 * 181);
    }
    CHECK(test::throws([&] {
        hal::RenderConfig config;
        config.look.bloom = 1.5f;
        hal::RenderOutput out;
        metal.render(config, out);
    }));
}

void test_files() {
    const auto directory = std::filesystem::temp_directory_path();
    const auto write = [&](const char* name, const char* text) {
        const std::string path = (directory / name).string();
        std::ofstream(path) << text;
        return path;
    };
    const io::Shot shot = io::load_shot(write("sora_optics_shot.json",
        R"({"camera": {"f_stop": 2.8, "focus_distance": 3.5, "aperture_blades": 7}})"));
    CHECK(shot.f_stop && std::abs(*shot.f_stop - 2.8f) < 1e-6f && !shot.aperture);
    CHECK(shot.focus_distance && *shot.focus_distance == 3.5f && shot.aperture_blades && *shot.aperture_blades == 7u);
    CHECK(test::throws([&] {
        io::load_shot(write("sora_optics_shot.json", R"({"camera": {"f_stop": 2, "aperture": 0.1}})"));
    }));
    const scene::Program program = io::load_scene(write("sora_optics_scene.json",
        R"({"camera": {"aperture": 0.05, "focus_distance": 2, "aperture_blades": 5}, "instances": []})"));
    const scene::Camera camera = program.session.current().state->camera;
    CHECK(camera.aperture_radius == 0.05f && camera.focus_distance == 2.0f && camera.aperture_blades == 5u);
}

}  // namespace

int main() {
    test_aperture_samples();
    test_lens_rays_meet_in_focus();
    test_glow();
    test_lens_falloff();
    test_files();
    auto metal = hal::make_metal_backend();
    auto cpu = hal::make_cpu_backend();
    test_depth_of_field(*metal, *cpu);
    test_optics_on_gpu(*metal);
    return test::finish();
}
