// Light of the sun that fog scatters: closed-form answers with and without something in its way, the same light from a
// mesh, lamps and the sun side by side, and the bits of images that have nothing to do with it.
#include "test_util.hpp"

#include <cstring>
#include <memory>
#include <numbers>

using namespace sora;
using namespace sora::scene;

namespace {

constexpr double kPiD = std::numbers::pi;

std::unique_ptr<hal::RenderBackend> metal, cpu;

struct Stage {
    SceneSession session;
    SceneDelta delta;

    void add(Mesh m, MaterialDesc material, const Affine& at) {
        const auto mesh = session.reserve_mesh();
        delta.set_mesh(mesh, std::move(m));
        const auto handle = session.reserve_material();
        delta.set_material(handle, material);
        delta.set_instance(session.reserve_instance(), {mesh, handle, still(at), true});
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

void near(const std::string& label, double value, double expected, double tolerance) {
    std::printf("  %-52s %.6g, expected %.6g\n", label.c_str(), value, expected);
    CHECK(std::abs(value - expected) <= tolerance);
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

void check_parity(const std::string& label, const Snapshot& s, const hal::RenderConfig& config, double tolerance) {
    const double error = relative_l1(render(*metal, s, config), render(*cpu, s, config));
    std::printf("  parity %-45s relative L1 %.2e\n", label.c_str(), error);
    CHECK(error < tolerance);
}

bool same_image(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    return a.linear.size() == b.linear.size() &&
           std::memcmp(a.linear.data(), b.linear.data(), a.linear.size() * sizeof(Vec3)) == 0 &&
           a.stats.path_rays == b.stats.path_rays && a.stats.shadow_rays == b.stats.shadow_rays;
}

FogDesc haze() {
    FogDesc fog{};
    fog.density = 0.12f;
    fog.height_falloff = 0.35f;
    fog.base_height = 0.5f;
    fog.scatter_albedo = {0.9f, 0.8f, 0.6f};
    fog.anisotropy_g = 0.5f;
    return fog;
}
SunDesc sun_from(Vec3 direction) { return {direction, 0.53f, {30000.0f, 26000.0f, 20000.0f}, true}; }

// What haze() scatters of the light of that sun, per unit of length at height y, towards an eye that looks along `view`.
double density_at(double y) { return 0.12 * std::exp(-0.35 * (y - 0.5)); }
double scattered_at(double y, Vec3 sun, Vec3 view) {
    const Vec3 d = normalize(sun);
    const double half = 0.53 * kPiD / 360, solid_angle = 4 * kPiD * std::pow(std::sin(half / 2), 2);
    const double cosine = static_cast<double>(dot(d, view));
    const double phase = (1 - 0.25) / (4 * kPiD * std::pow(1.25 - cosine, 1.5));
    return density_at(y) * std::exp(-density_at(y) / (0.35 * static_cast<double>(d.y))) * phase * solid_angle;
}

// Along a level line of sight the way to the sun is the same everywhere, so the integral over it is known.
void test_open_sky() {
    std::printf("sun in fog, nothing in its way\n");
    constexpr double kY = 1.2;
    for (Vec3 to_sun : {Vec3{0.4f, 1, 0.3f}, Vec3{0.3f, 0.2f, -1}, Vec3{0, 0.5f, 1}})
        for (bool wall : {true, false}) {
            if (wall && to_sun.z < 0.0f) continue;  // it would throw a shadow
            Stage s;
            // A black wall 5 in front of the camera, or an endless view.
            if (wall)
                s.add(make_quad(), matte(0.0f), translation({0, 1.2f, -5}) * rotation_x(kPi / 2) * scaling({0.5f, 1, 0.5f}));
            s.delta.set_camera({{0, 1.2f, 0}, {0, 1.2f, -5}, {0, 1, 0}, 0.1f}).set_fog(haze()).set_sun(sun_from(to_sun));
            const Snapshot snapshot = s.commit();
            const double depth = density_at(kY) * 5, stopped = wall ? 1 - std::exp(-depth) : 1;
            const double value = scattered_at(kY, to_sun, {0, 0, -1}) / density_at(kY) * stopped;
            for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
                const auto out = render(*backend, snapshot, settings(16, 16, 64, 3));
                Vec3 sum = vec3(0.0f);
                for (Vec3 c : out.linear) sum = sum + c * (1.0f / 256);
                near(std::string(wall ? "to a wall" : "endless") + ", red, " + backend->name(), static_cast<double>(sum.x),
                     0.9 * 30000 * value, 0.003 * 0.9 * 30000 * value);
                near(std::string(wall ? "to a wall" : "endless") + ", blue, " + backend->name(), static_cast<double>(sum.z),
                     0.6 * 20000 * value, 0.003 * 0.6 * 20000 * value);
                CHECK(out.stats.shadow_rays <= 4u * 256 * 64);  // no more than lamps took on their own
            }
        }
    // Fog that is as dense at any height lets nothing through from infinitely far away.
    Stage deep;
    FogDesc fog = haze();
    fog.height_falloff = 0.0f;
    deep.delta.set_camera({{0, 1, 0}, {0, 1, -5}, {0, 1, 0}, 40.0f}).set_fog(fog).set_sun(sun_from({0.4f, 1, 0.3f}));
    const Snapshot dark = deep.commit();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) CHECK(render(*backend, dark, settings(16, 16, 4, 3)).stats.mean_luminance == 0.0);
}

// A roof 4 above the ground with a window, 2 deep, of slats half a unit wide with gaps as wide as they are. Everything is
// black, so whatever is seen is the fog under the gaps. A small lamp may hang in the way to the camera.
constexpr Vec3 kSlantedSun{0.3f, 1, 0};
Snapshot blinds(bool sun, bool lamp) {
    Stage s;
    const auto slab = [&](float x0, float x1, float z0, float z1) {
        s.add(make_quad(), matte(0.0f), translation({0.5f * (x0 + x1), 4, 0.5f * (z0 + z1)}) *
                                            scaling({x1 - x0, 1, z1 - z0}));
    };
    slab(-30, 30, 1, 40);
    slab(-30, 30, -40, -1);
    slab(-30, -5.65f, -1, 1);
    slab(6.85f, 30, -1, 1);
    // Gaps around 0.6 + k reach the height 2 at x = k.
    for (int k = -6; k < 6; ++k) slab(static_cast<float>(k) + 0.85f, static_cast<float>(k) + 1.35f, -1, 1);
    s.add(make_quad(), matte(0.0f), translation({0, 0, -1}) * rotation_x(kPi / 2) * scaling({60, 1, 60}));
    if (lamp)
        s.add(make_quad(), make_emitter(vec3(60.0f)), translation({0, 3.5f, 4}) * rotation_x(kPi) * scaling(vec3(0.2f)));
    s.delta.set_camera({{0, 2, 10}, {0, 2, 0}, {0, 1, 0}, 14.0f}).set_fog(haze());
    if (sun) s.delta.set_sun(sun_from(kSlantedSun));
    return s.commit();
}

void test_shafts() {
    std::printf("shafts of sunlight through blinds\n");
    const Snapshot s = blinds(true, false);
    const auto config = settings(128, 72, 256, 4);
    // Along the middle of the shaft at x = 0 the fog is lit from 9 to 11 away.
    const double rho = density_at(2), lit = (std::exp(-9 * rho) - std::exp(-11 * rho)) / rho;
    const double expected = scattered_at(2, kSlantedSun, {0, 0, -1}) * lit * 0.8 * 26000;
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        auto c = config;
        if (backend == cpu.get()) c.spp = 64;
        const test::Image image = test::to_image(render(*backend, s, c));
        const double per_unit = 72 / (2 * 10 * std::tan(7 * kPiD / 180));  // pixels, at the distance of the window
        const auto band = [&](double x) {
            const int column = static_cast<int>(64 + x * per_unit);
            return test::region_mean(128, column - 2, column + 2, 34, 38, 1)(image);
        };
        std::printf("  %s: shafts %.4g %.4g %.4g, between them %.4g %.4g\n", backend->name(), band(-1), band(0), band(1),
                    band(-0.5), band(0.5));
        near(std::string("in the middle of a shaft, ") + backend->name(), band(0), expected, 0.02 * expected);
        for (double x : {-0.5, 0.5}) CHECK(band(x) == 0.0);  // all of the way is in the shade
        for (double x : {-1.0, 1.0}) CHECK(band(x) > 0.8 * expected);
        double brightest = 0;
        for (double v : image) brightest = std::max(brightest, v);
        CHECK(brightest < 6 * expected);
    }
    check_parity("shafts", s, settings(128, 72, 16, 4), 1e-5);
    check_parity("shafts and a lamp", blinds(true, true), settings(128, 72, 16, 4), 1e-5);
}

// The light of a room: a floor, a glossy ball, a wall that throws a shadow into the fog.
void add_room(Stage& s, FogDesc fog) {
    s.add(make_quad(), matte(0.6f), scaling({8, 1, 8}));
    s.add(make_sphere(3), make_material({0.9f, 0.7f, 0.4f}, 0.3f, 1.0f), translation({-1, 0.5f, 0}) * scaling(vec3(0.5f)));
    s.add(make_box(), matte(0.5f), translation({0.8f, 1, 0}) * scaling({1.5f, 2, 0.2f}));
    s.delta.set_camera({{0, 1.6f, 5}, {0, 0.8f, 0}, {0, 1, 0}, 42.0f}).set_fog(fog);
}
// Large, so that a mesh of the same size is easy to find.
SunDesc large_sun() { return {{0.5f, 1.0f, -0.6f}, 12.0f, vec3(60.0f), true}; }

test::Replicates images(hal::RenderBackend& backend, const Snapshot& s, int first_seed) {
    auto config = settings(64, 36, &backend == cpu.get() ? 128 : 512, 5);
    return test::replicate(8, [&](int r) {
        config.seed = static_cast<std::uint32_t>(first_seed + r);
        return test::to_image(render(backend, s, config));
    });
}

// Two estimates of the same light, overall and in 8 x 8 tiles. Where nothing but sunlit fog is seen there is next to no
// noise, so besides 5.5 standard errors the difference may be as large as what a mesh far away differs from the sun.
void check_same(const std::string& label, const test::Replicates& a, const test::Replicates& b) {
    const auto differ = [&](int x0, int x1, int y0, int y1) {
        const auto light = test::region_mean(64, x0, x1, y0, y1, 3);
        const test::Estimate ea = test::estimate(a, light), eb = test::estimate(b, light);
        const double sigma = std::sqrt(ea.variance_of_mean + eb.variance_of_mean);
        CHECK(std::abs(ea.mean - eb.mean) <= 5.5 * sigma + 5e-4 * eb.mean);
        return ea.mean / eb.mean - 1;
    };
    std::printf("  %-52s %+.3f%%", label.c_str(), 100 * differ(0, 64, 0, 36));
    double worst = 0;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            worst = std::max(worst, std::abs(differ(x * 8, x * 8 + 8, y * 36 / 8, (y + 1) * 36 / 8)));
    std::printf(", worst tile %.2f%%\n", 100 * worst);
    CHECK(worst < 0.02);
}

// Light samples for lamps know nothing of the sun, but find the same light if it comes from a mesh as far away, on
// segments of any depth.
void test_against_emitter() {
    std::printf("the same light in fog from the sun and from a mesh\n");
    constexpr float kFar = 1e5f;
    Stage sky, mesh;
    for (Stage* s : {&sky, &mesh}) add_room(*s, haze());
    sky.delta.set_sun(large_sun());
    // A cap of the sphere around the scene, slightly larger than the sun to make up for its corners.
    const Frame f = make_frame(normalize(large_sun().direction));
    Mesh cap;
    cap.positions.push_back(f.n * kFar);
    constexpr std::uint32_t kCorners = 128;
    const double step = 2 * kPiD / kCorners, edge = std::tan(6.0 * kPiD / 180) / std::sqrt(std::sin(step) / step);
    for (std::uint32_t i = 0; i < kCorners; ++i)
        cap.positions.push_back(to_world(f, vec3(static_cast<float>(edge * std::cos(i * step)),
                                                 static_cast<float>(edge * std::sin(i * step)), 1.0f)) * kFar);
    for (std::uint32_t i = 0; i < kCorners; ++i)
        cap.indices.insert(cap.indices.end(), {0, 1 + (i + 1) % kCorners, 1 + i});
    mesh.add(cap, make_emitter(large_sun().radiance), identity());
    const Snapshot a = sky.commit(), b = mesh.commit();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()})
        check_same(std::string("sun against mesh, ") + backend->name(), images(*backend, a, 1), images(*backend, b, 1));
}

// Nothing counts twice: lamp, sun and the uniform light in the fog give the sum of what each gives alone.
void test_lights_add_up() {
    std::printf("lamp, sun and uniform light in fog\n");
    const auto scene = [](bool lamp, bool sun, bool uniform) {
        Stage s;
        FogDesc fog = haze();
        if (uniform) fog.inscatter_radiance = {0.3f, 0.4f, 0.6f};
        add_room(s, fog);
        s.add(make_quad(), make_emitter(vec3(lamp ? 15.0f : 0.0f)),
              translation({-1, 3, 1}) * rotation_x(kPi) * scaling(vec3(0.5f)));
        if (sun) s.delta.set_sun(large_sun());
        return s.commit();
    };
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        test::Replicates sum = images(*backend, scene(true, false, false), 1);
        for (const test::Replicates& part :
             {images(*backend, scene(false, true, false), 11), images(*backend, scene(false, false, true), 21)})
            for (std::size_t r = 0; r < sum.images.size(); ++r)
                for (std::size_t i = 0; i < sum.images[r].size(); ++i) sum.images[r][i] += part.images[r][i];
        check_same(std::string("all against the sum, ") + backend->name(), images(*backend, scene(true, true, true), 31), sum);
    }
    check_parity("lamp, sun and uniform light", scene(true, true, true), settings(96, 54, 32, 5), 0.01);
}

// A sun that is off or black leaves the bits of fog alone, and so does fog without density those of a sunny scene.
void test_bits() {
    std::printf("scenes without sun or without fog\n");
    const auto rain = make_builtin_scene("cinema_rain").session.current();
    auto same_rain = make_builtin_scene("cinema_rain");
    SunDesc off = sun_from({0.4f, 1, 0.3f}), black = off;
    off.enabled = false;
    black.radiance = vec3(0.0f);
    const Snapshot no_sun = same_rain.session.commit(SceneDelta().set_sun(off));
    Stage clear, misty;
    for (Stage* s : {&clear, &misty}) add_room(*s, FogDesc{});
    FogDesc none = haze();
    none.density = 0.0f;
    misty.delta.set_fog(none);
    for (Stage* s : {&clear, &misty}) s->delta.set_sun(sun_from({0.4f, 1, 0.3f}));
    const Snapshot a = clear.commit(), b = misty.commit();
    Stage bare, dim;
    for (Stage* s : {&bare, &dim}) {
        add_room(*s, haze());
        s->add(make_quad(), make_emitter(vec3(15.0f)), translation({0, 3, 1}) * rotation_x(kPi));
    }
    dim.delta.set_sun(black);
    const Snapshot c = bare.commit(), d = dim.commit();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto config = settings(80, 45, 8, 6);
        CHECK(same_image(render(*backend, rain, config), render(*backend, no_sun, config)));
        CHECK(same_image(render(*backend, a, config), render(*backend, b, config)));
        CHECK(same_image(render(*backend, c, config), render(*backend, d, config)));
    }
}

}  // namespace

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    test_open_sky();
    test_shafts();
    test_against_emitter();
    test_lights_add_up();
    test_bits();
    return test::finish();
}
