// Light samples towards the environment map and the sun, and spots: closed-form answers, the same light from meshes,
// noise, and the backends against each other. Everything uses small images, so that the CPU keeps up.
#include "test_util.hpp"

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

    Handle<MaterialDesc> material(MaterialDesc m) {
        const auto h = session.reserve_material();
        delta.set_material(h, m);
        return h;
    }
    std::uint32_t texture(TextureDesc t) {
        const auto h = session.reserve_texture();
        delta.set_texture(h, std::move(t));
        return h.index;
    }
    Handle<MaterialDesc> add(Mesh m, MaterialDesc material_, const Affine& at) {
        const auto mesh = session.reserve_mesh();
        delta.set_mesh(mesh, std::move(m));
        const auto handle = material(material_);
        delta.set_instance(session.reserve_instance(), {mesh, handle, still(at), true});
        return handle;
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
    CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
    return out;
}

double mean(const hal::RenderOutput& out) { return out.stats.mean_luminance; }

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

// Black, except for what `radiance` says about column and row.
TextureDesc make_map(std::uint32_t width, std::uint32_t height, const std::function<float(std::uint32_t, std::uint32_t)>& radiance) {
    TextureDesc map{width, height, {}, {}};
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x) {
            const float v = radiance(x, y);
            map.linear.insert(map.linear.end(), {v, v, v, 1.0f});
        }
    return map;
}
// A sky of 0.2 with one texel that is brighter than all the rest together, 45 degrees high.
TextureDesc hot_map() {
    return make_map(256, 128, [](std::uint32_t x, std::uint32_t y) { return x == 100 && y == 32 ? 2e4f : 0.2f; });
}

double map_value(const std::vector<Texel>& image, const TextureDesc& map, Vec2 uv) {
    const BilinearTap t = bilinear_tap(uv, map.width, map.height, true);
    return static_cast<double>(mix_texels(t, image[t.i00], image[t.i10], image[t.i01], image[t.i11]).color.x);
}

// Integral of f(radiance, direction) over the sphere, with 4 x 4 points per texel.
double integrate(const TextureDesc& map, const std::function<double(double, Vec3)>& f) {
    const std::vector<Texel> image = texels(map);
    const std::uint32_t columns = map.width * 4, rows = map.height * 4;
    double sum = 0;
    for (std::uint32_t y = 0; y < rows; ++y)
        for (std::uint32_t x = 0; x < columns; ++x) {
            const Vec2 uv = texel_uv(x, y, 0.5f, 0.5f, columns, rows);
            sum += f(map_value(image, map, uv), equirect_direction(uv)) * std::sin(kPiD * (y + 0.5) / rows);
        }
    return sum * 2 * kPiD * kPiD / (static_cast<double>(columns) * rows);
}

// --- Shared arithmetic -----------------------------------------------------------------------

void test_sky_table() {
    std::printf("table of the environment map\n");
    const TextureDesc map = make_map(16, 8, [](std::uint32_t x, std::uint32_t y) {
        return x == 15 && y == 3 ? 1000.0f : y == 6 ? 0.0f : static_cast<float>((x * 7 + y * 5) % 11);
    });
    const SkyTable table = build_sky_table(map);
    const auto image = texels(map);
    CHECK(table.entries.size() == 8 + 16 * 8);
    // Chances that the two alias tables really give.
    const auto chances = [](const SkyTexel* e, std::uint32_t n) {
        std::vector<double> p(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            p[i] += static_cast<double>(e[i].threshold) / n;
            p[e[i].alias] += (1.0 - static_cast<double>(e[i].threshold)) / n;
        }
        return p;
    };
    const auto rows = chances(table.entries.data(), 8);
    double worst = 0, sum = 0, brightest = 0, dimmest_cover = 1e9;
    for (std::uint32_t y = 0; y < 8; ++y) {
        const auto columns = chances(&table.entries[8 + y * 16], 16);
        for (std::uint32_t x = 0; x < 16; ++x) {
            const double density = static_cast<double>(table.entries[8 + y * 16 + x].density);
            worst = std::max(worst, std::abs(rows[y] * columns[x] * 128 - density));
            sum += density / 128;
            // Anywhere in a texel, interpolation gives at most what its density stands for.
            for (float fx : {0.0f, 0.3f, 0.5f, 0.99f})
                for (float fy : {0.0f, 0.5f, 0.99f}) {
                    const double v = map_value(image, map, texel_uv(x, y, fx, fy, 16, 8));
                    if (v <= 0) continue;
                    CHECK(density > 0);
                    const double ratio = v * std::sin(kPiD * (y + 0.5) / 8) / density;
                    brightest = std::max(brightest, ratio);
                    if (v > 900) dimmest_cover = std::min(dimmest_cover, ratio);
                }
        }
    }
    near("sum of all chances", sum, 1, 1e-6);
    near("worst error of a density", worst, 0, 1e-4);
    near("largest radiance over density, at the peak", brightest, dimmest_cover, 0.1 * brightest);
    near("integral", table.integral, integrate(map, [](double v, Vec3) { return v; }), 0.05 * table.integral);

    // Against the definition, texel by texel, for all ways to keep an image and the smallest ones.
    for (const auto& [width, height] : {std::pair{16u, 8u}, {5u, 1u}, {1u, 4u}, {2u, 2u}, {7u, 3u}})
        for (int kind = 0; kind < 3; ++kind) {
            TextureDesc t{width, height, {}, {}};
            for (std::uint32_t i = 0; i < width * height * 4; ++i) {
                const int v = static_cast<int>(i * 73 % 256);
                if (kind == 0) t.linear.push_back(static_cast<float>(v) * 0.1f);
                else (kind == 1 ? t.srgb8 : t.unorm8).push_back(static_cast<std::uint8_t>(v));
            }
            const auto colors = texels(t);
            const auto got = build_sky_table(t);
            std::vector<double> weights;
            double all = 0;
            for (std::uint32_t y = 0; y < height; ++y)
                for (std::uint32_t x = 0; x < width; ++x) {
                    float peak = 0;
                    for (std::uint32_t dy = 0; dy < 3; ++dy)
                        for (std::uint32_t dx = 0; dx < 3; ++dx) {
                            const std::uint32_t row = std::clamp(y + dy, 1u, height) - 1u;
                            peak = std::max(peak, luminance(colors[row * width + (x + dx + width - 1) % width].color));
                        }
                    weights.push_back(static_cast<double>(peak) * std::sin(kPiD * (y + 0.5) / height));
                    all += weights.back();
                }
            for (std::size_t i = 0; i < weights.size(); ++i) {
                const double wanted = weights[i] / all * static_cast<double>(weights.size());
                CHECK(std::abs(static_cast<double>(got.entries[height + i].density) - wanted) < 1e-5 * (wanted + 1));
            }
        }

    // Nothing to aim at: no chances, but also nothing undefined.
    for (const SkyTexel& e : build_sky_table(make_map(4, 2, [](auto, auto) { return 0.0f; })).entries)
        CHECK(e.density == 0.0f && e.alias < 4 && e.threshold >= 0.0f && e.threshold <= 1.0f);
}

void test_sun_arithmetic() {
    std::printf("disc of the sun\n");
    for (float degrees : {0.01f, 0.53f, 30.0f, 180.0f}) {
        SceneState state;
        state.sun = {{0.3f, -2.0f, 0.1f}, degrees, vec3(1.0f), true};
        const SkyLights s = build_sky_lights(state, {}, {});
        CHECK(s.lamp_share == 0.0f && s.map_share == 0.0f && s.sun_share == 1.0f);
        const double half = static_cast<double>(degrees) * kPiD / 360;
        near("solid angle", 1.0 / static_cast<double>(sun_pdf(s)) / (4 * kPiD * std::pow(std::sin(half / 2), 2)), 1, 1e-4);
        double chord2 = 0;
        int outside = 0;
        const int n = 4096;
        for (int i = 0; i < n; ++i) {
            const Vec3 d = sample_sun(s, sample_2d(kSamplerSobol, 1, 0, static_cast<u32>(i), 0));
            CHECK(std::abs(length(d) - 1) < 1e-6f);
            const Vec3 c = d - s.sun_direction;
            chord2 += static_cast<double>(dot(c, c) / s.sun_chord2) / n;
            outside += !in_sun(s, d);
        }
        near("mean chord^2 of a uniform disc", chord2, 0.5, 0.005);
        CHECK(outside <= n / 100);  // on the edge, by rounding
    }
    // The largest random numbers stay valid and leave no choice without a share.
    SkyLights s{};
    s.lamp_share = 0.3f;
    s.map_share = 0.7f;
    for (float u : {0.0f, 0.29f, 0.3f, 0.99999994f}) {
        const LightChoice c = choose_light(s, {u, 0.5f});
        CHECK(c.u.x >= 0.0f && c.u.x < 1.0f && c.share > 0.0f && c.source == (u < 0.3f ? kFromLamps : kFromMap));
    }
}

// --- Environment map -------------------------------------------------------------------------

// Far enough for directions to be the same all over the scene, up to 5e-5.
constexpr float kFar = 1e5f;

// The part of the sphere with the given texels, seen from inside, as a mesh far away that shows the map.
Mesh sky_patch(const TextureDesc& map, std::uint32_t x0, std::uint32_t x1, std::uint32_t y0, std::uint32_t y1) {
    Mesh m;
    const std::uint32_t nx = (x1 - x0) * 4, ny = (y1 - y0) * 4;
    for (std::uint32_t j = 0; j <= ny; ++j)
        for (std::uint32_t i = 0; i <= nx; ++i) {
            const Vec2 uv = texel_uv(x0, y0, static_cast<float>(i) / 4, static_cast<float>(j) / 4, map.width, map.height);
            m.uvs.push_back(uv);
            m.positions.push_back(equirect_direction(uv) * kFar);
        }
    for (std::uint32_t j = 0; j < ny; ++j)
        for (std::uint32_t i = 0; i < nx; ++i) {
            const std::uint32_t a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1;
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        }
    // Fronts have to face the origin.
    const Vec3 v0 = m.positions[m.indices[0]], v1 = m.positions[m.indices[1]], v2 = m.positions[m.indices[2]];
    if (dot(cross(v1 - v0, v2 - v0), v0) > 0.0f)
        for (std::size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i], m.indices[i + 1]);
    return m;
}

// Things that treat light samples differently: matte, glossy, glass, a pane, a leaf and a coat, on a floor.
void add_things(Stage& s) {
    s.add(make_quad(), matte(0.6f), scaling({8, 1, 8}));
    s.add(make_sphere(3), make_material({0.9f, 0.7f, 0.4f}, 0.3f, 1.0f), translation({-1.6f, 0.5f, 0}) * scaling(vec3(0.5f)));
    s.add(make_sphere(3), make_glass(), translation({-0.5f, 0.5f, 0}) * scaling(vec3(0.5f)));
    MaterialDesc pane = make_glass();
    pane.thin = 1;
    s.add(make_box(), pane, translation({0.6f, 0.6f, 0}) * scaling({0.8f, 0.8f, 0.05f}));
    MaterialDesc leaf = matte(0.5f);
    leaf.subsurface = 0.8f;
    leaf.thin = 1;
    s.add(make_quad(), leaf, translation({1.6f, 0.7f, 0}) * rotation_x(1.0f) * scaling(vec3(0.8f)));
    MaterialDesc coat = make_material({0.6f, 0.1f, 0.1f}, 0.6f);
    coat.clearcoat = 1.0f;
    s.add(make_box(), coat, translation({0.6f, 0.2f, 1.2f}) * scaling(vec3(0.4f)));
    s.delta.set_camera({{0, 2.2f, 5}, {0, 0.4f, 0}, {0, 1, 0}, 42.0f});
}

// Two scenes that must have the same mean, by independent renderings.
void check_same(const std::string& label, const Snapshot& a, const Snapshot& b, std::uint32_t spp) {
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        auto config = settings(64, 36, backend == cpu.get() ? spp / 2 : spp, 6);
        const auto run = [&](const Snapshot& s) {
            return test::replicate(8, [&](int r) {
                config.seed = static_cast<std::uint32_t>(r + 1);
                return test::to_image(render(*backend, s, config));
            });
        };
        test::compare("  " + label + ", " + backend->name(), 64, 36, run(a), run(b));
    }
}

void test_map_against_emitter() {
    std::printf("the same light from the map and from a mesh\n");
    // A lamp with soft edges, about 11 x 11 degrees in size and high in the sky.
    const TextureDesc map = make_map(128, 64, [](std::uint32_t x, std::uint32_t y) {
        return x >= 40 && x < 44 && y >= 14 && y < 18 ? 200.0f : 0.0f;
    });
    Stage sky, mesh;
    for (Stage* s : {&sky, &mesh}) add_things(*s);
    sky.delta.set_environment_map(map);
    MaterialDesc glow = make_emitter(vec3(1.0f));
    glow.emission_tex = mesh.texture(map);
    mesh.add(sky_patch(map, 39, 45, 13, 19), glow, identity());
    const Snapshot from_sky = sky.commit(), from_mesh = mesh.commit();
    check_same("map against mesh", from_sky, from_mesh, 1024);
    check_parity("map", from_sky, settings(96, 54, 32, 6), 0.01);
}

// A floor that sees the whole upper half, without anything on it. The exact answer is known, and so is the noise that
// a path tracer has which finds the map with scattered rays only: every sample is the albedo times the radiance found.
void test_map_noise() {
    std::printf("noise under a map with a hot texel\n");
    const TextureDesc map = hot_map();
    Stage s;
    s.add(make_quad(), matte(0.5f), scaling(vec3(10.0f)));
    s.delta.set_environment_map(map).set_camera({{0, 2, 0}, {0, 0, 0}, {0, 0, -1}, 40.0f});
    const Snapshot snapshot = s.commit();
    const auto up = [](Vec3 d) { return std::max(static_cast<double>(d.y), 0.0) / kPiD; };
    const double expected = 0.5 * integrate(map, [&](double v, Vec3 d) { return v * up(d); });
    const double square = 0.25 * integrate(map, [&](double v, Vec3 d) { return v * v * up(d); });
    const double misses_only = square - expected * expected;
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        auto config = settings(128, 128, 1, 1);
        config.sampler = kSamplerPcg;
        const auto out = render(*backend, snapshot, config);
        double variance = 0, largest = 0;
        for (Vec3 c : out.linear) {
            const double v = static_cast<double>(c.x);
            variance += (v - expected) * (v - expected) / static_cast<double>(out.linear.size());
            largest = std::max(largest, v);
        }
        near(std::string("mean of 1 spp, ") + backend->name(), mean(out), expected, 0.02 * expected);
        std::printf("  %s: variance %.3g, %.0f times less than with misses only; brightest pixel %.1f times the mean\n",
                    backend->name(), variance, misses_only / variance, largest / expected);
        CHECK(misses_only > 100 * variance);
        // No fireflies: all nine texels around the hot one have its chance, so a sample at its peak counts nine times
        // the light it brings. Without them, the rim of the peak would be 1e5 times too bright.
        CHECK(largest < 9.5 * expected);
        config = settings(32, 32, 256, 1);
        near(std::string("mean of 256 spp, ") + backend->name(), mean(render(*backend, snapshot, config)), expected,
             0.003 * expected);
    }
    check_parity("hot texel", snapshot, settings(64, 64, 16, 1), 1e-3);

    // A white object in a white sky stays invisible, however light and scattered samples share the work.
    Stage furnace;
    furnace.add(make_sphere(4), make_material(vec3(1.0f), 1, 0, 0), identity());
    furnace.delta.set_environment_map(make_map(64, 32, [](auto, auto) { return 1.0f; }));
    const Snapshot white = furnace.commit();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()})
        near(std::string("white furnace, ") + backend->name(), mean(render(*backend, white, settings(64, 64, 64, 8))), 1, 0.003);
    // A black map gives nothing and breaks nothing.
    furnace.delta.set_environment_map(make_map(4, 2, [](auto, auto) { return 0.0f; })).set_environment(vec3(1.0f));
    const Snapshot black = furnace.commit();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()})
        near(std::string("black map, ") + backend->name(), mean(render(*backend, black, settings(64, 64, 32, 8))), 1, 0.003);
}

// --- Sun -------------------------------------------------------------------------------------

void test_sun_penumbra() {
    std::printf("shadow of an edge in the sun\n");
    constexpr double kHeight = 1.0, kRadiance = 2e5;
    const double radius = 0.265 * kPiD / 180;
    // The sun stands 45 degrees high towards +x. The shadow of the edge at x = 1 is at x = 0, and the penumbra is
    // 2 h * angle wide: the edge is h * sqrt(2) away and light falls in at 45 degrees.
    const double half_width = 2 * kHeight * radius;
    Stage s;
    s.add(make_quad(), matte(0.5f), scaling(vec3(4.0f)));
    s.add(make_quad(), matte(0.0f), translation({2.0f, 1.0f, 0}) * scaling({2, 1, 4}));
    SunDesc sun;
    sun.direction = {1, 1, 0};
    sun.radiance = vec3(static_cast<float>(kRadiance));
    CHECK(sun.angular_diameter_deg == 0.53f);
    s.delta.set_sun(sun);
    // The picture is 6 half widths across.
    const double view = 6 * half_width, distance = 0.5;
    s.delta.set_camera({{0, static_cast<float>(distance), 0}, {0, 0, 0}, {0, 0, -1},
                        static_cast<float>(2 * std::atan(view / 2 / distance) * 180 / kPiD)});
    const Snapshot snapshot = s.commit();
    CHECK(features(*snapshot.state) == kFeatureSun);
    const double lit = 0.5 * kRadiance * 4 * std::pow(std::sin(radius / 2), 2) * std::sqrt(0.5);
    constexpr std::uint32_t kSide = 60;
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, snapshot, settings(kSide, kSide, 64, 1));
        double worst = 0, tenth = 0, ninetieth = 0;
        for (std::uint32_t x = 0; x < kSide; ++x) {
            double value = 0;
            for (std::uint32_t y = 0; y < kSide; ++y) value += static_cast<double>(out.linear[y * kSide + x].x) / kSide / lit;
            // Part of a disc on the free side of a line. The shade lies towards +x.
            const double at = ((x + 0.5) / kSide - 0.5) * view / half_width;
            const double c = std::clamp(-at, -1.0, 1.0);
            const double expected = 0.5 + (c * std::sqrt(1 - c * c) + std::asin(c)) / kPiD;
            worst = std::max(worst, std::abs(value - expected));
            if (value > 0.9) ninetieth = at;
            if (value > 0.1) tenth = at;
        }
        std::printf("  %s: 90%% to 10%% within %.2f of the half width %.5f\n", backend->name(), tenth - ninetieth, half_width);
        near(std::string("worst error of the profile, ") + backend->name(), worst, 0, 0.02);
        near(std::string("in full sun, ") + backend->name(), static_cast<double>(out.linear[0].x), lit, 1e-3 * lit);
        near(std::string("in the shade, ") + backend->name(), static_cast<double>(out.linear[kSide - 1].x), 0, 0);
    }
    check_parity("penumbra", snapshot, settings(kSide, kSide, 16, 1), 0.005);
}

void test_sun_seen() {
    std::printf("the sun in the picture\n");
    Stage s;
    s.add(make_quad(), matte(0.5f), translation({0, -5, 0}));
    SunDesc sun;
    sun.direction = {1, 2, -3};
    sun.radiance = {100, 50, 25};
    s.delta.set_sun(sun).set_camera({{0, 0, 0}, {1, 2, -3}, {0, 1, 0}, 1.0f});
    const Snapshot snapshot = s.commit();
    const double part = kPiD / 4 * std::pow(std::tan(0.265 * kPiD / 180) / std::tan(0.5 * kPiD / 180), 2);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, snapshot, settings(128, 128, 16, 2));
        near(std::string("mean, ") + backend->name(), mean(out),
             part * static_cast<double>(luminance(sun.radiance)), 0.02 * part * 100);
        CHECK(out.linear[64 * 128 + 64] == sun.radiance && out.linear[0] == vec3(0.0f));
    }
    // It changes, goes and comes back without anything else in the scene changing.
    const auto with = [&](bool enabled, float radiance) {
        SunDesc d = sun;
        d.enabled = enabled;
        d.radiance = vec3(radiance);
        return s.session.commit(SceneDelta().set_sun(d));
    };
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto centre = [&](const Snapshot& n) { return render(*backend, n, settings(16, 16, 1, 1)).linear[8 * 16 + 8].x; };
        CHECK(centre(with(true, 7)) == 7.0f);
        CHECK(centre(with(false, 7)) == 0.0f);
        CHECK(centre(with(true, 3)) == 3.0f);
    }
}

// A large sun, so that scattered rays find it often and both kinds of samples matter.
SunDesc large_sun() { return {{0.5f, 1.0f, 0.4f}, 12.0f, vec3(60.0f), true}; }

void test_sun_against_emitter() {
    std::printf("the same light from the sun and from a mesh\n");
    Stage sky, mesh;
    for (Stage* s : {&sky, &mesh}) add_things(*s);
    sky.delta.set_sun(large_sun());
    // A cap of the sphere around the scene, slightly larger than the sun to make up for its corners.
    const Frame f = make_frame(normalize(large_sun().direction));
    Mesh cap;
    cap.positions.push_back(f.n * kFar);
    constexpr std::uint32_t kCorners = 128;
    const double angle = 6.0 * kPiD / 180, step = 2 * kPiD / kCorners;
    const double edge = std::tan(angle) / std::sqrt(std::sin(step) / step);
    for (std::uint32_t i = 0; i < kCorners; ++i)
        cap.positions.push_back(to_world(f, vec3(static_cast<float>(edge * std::cos(i * step)),
                                                 static_cast<float>(edge * std::sin(i * step)), 1.0f)) * kFar);
    for (std::uint32_t i = 0; i < kCorners; ++i)
        cap.indices.insert(cap.indices.end(), {0, 1 + (i + 1) % kCorners, 1 + i});
    mesh.add(cap, make_emitter(large_sun().radiance), identity());
    const Snapshot from_sky = sky.commit();
    check_same("sun against mesh", from_sky, mesh.commit(), 1024);
    check_parity("sun", from_sky, settings(96, 54, 32, 6), 0.01);
}

// Lamps, map and sun share one light sample per surface. Together they give the sum of what each gives alone.
void test_all_lights_add_up() {
    std::printf("lamps, map and sun together\n");
    const auto scene = [](bool lamp, bool map, bool sun) {
        Stage s;
        add_things(s);
        MaterialDesc emitter = make_emitter(vec3(lamp ? 15.0f : 0.0f));
        s.add(make_quad(), emitter, translation({0, 3, 1}) * rotation_x(kPi));
        if (map) s.delta.set_environment_map(make_sky({}, 64, 32));
        if (sun) s.delta.set_sun(large_sun());
        return s.commit();
    };
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto images = [&](bool lamp, bool map, bool sun) {
            auto config = settings(64, 36, backend == cpu.get() ? 512 : 1024, 6);
            const Snapshot s = scene(lamp, map, sun);
            return test::replicate(8, [&](int r) {
                config.seed = static_cast<std::uint32_t>(1 + r + 8 * (lamp + 2 * map + 4 * sun));
                return test::to_image(render(*backend, s, config));
            });
        };
        test::Replicates sum = images(true, false, false);
        for (const test::Replicates& part : {images(false, true, false), images(false, false, true)})
            for (std::size_t r = 0; r < sum.images.size(); ++r)
                for (std::size_t i = 0; i < sum.images[r].size(); ++i) sum.images[r][i] += part.images[r][i];
        test::compare(std::string("  all against the sum, ") + backend->name(), 64, 36, images(true, true, true), sum);
    }
    check_parity("all lights", scene(true, true, true), settings(96, 54, 32, 6), 0.01);
}

// --- Spots -----------------------------------------------------------------------------------

void test_spots() {
    std::printf("spots\n");
    // A small lamp 4 above the floor that shines straight down; the camera hangs below it.
    constexpr double kHeight = 4, kSide = 0.02, kRadiance = 5e4, kAlbedo = 0.5;
    const auto smooth = [](double x) {
        x = std::clamp(x, 0.0, 1.0);
        return x * x * (3 - 2 * x);
    };
    const auto cone = [&](double c, double beam, double falloff) {
        const double b = std::cos(beam * kPiD / 360), f = std::cos(falloff * kPiD / 360);
        return c >= b ? 1.0 : c <= f ? 0.0 : smooth((c - f) / (b - f));
    };
    // Distance from the middle of a slit, as a part of half a period.
    const auto bars = [](double across, double period) { return 2 * std::abs(across / period - std::round(across / period)); };
    struct Case {
        const char* name;
        SpotDesc spot;
        std::function<double(double x, double z, double cosine)> shape;  // on a floor at distance one
        double edges;  // part of the pixels that may be wrong because an edge crosses them
    };
    const std::vector<Case> cases = {
        {"no shape", {}, [](double, double, double) { return 1.0; }, 0},
        {"cone 30 to 50 degrees", {.beam_angle_deg = 30, .falloff_angle_deg = 50},
         [&](double, double, double c) { return cone(c, 30, 50); }, 0},
        {"hard cone", {.beam_angle_deg = 40, .falloff_angle_deg = 40},
         [&](double, double, double c) { return cone(c, 40, 40.0001); }, 0.08},
        {"curve", {.curve = {1.0f, 0.2f, 0.8f, 0.0f}},
         [](double, double, double c) {
             const double x = std::acos(c) / (kPiD / 6);
             return x < 1 ? 1 - 0.8 * x : 0.2 + 0.6 * (x - 1);
         }, 0},
        {"soft bars", {.gobo_period = 0.4f, .gobo_open = 0.4f, .gobo_softness = 1.0f},
         [&](double x, double, double) { return smooth((0.8 - bars(x, 0.4)) / 0.8); }, 0},
        {"soft bars, turned", {.gobo_period = 0.4f, .gobo_open = 0.6f, .gobo_softness = 1.0f, .gobo_angle_deg = 90},
         [&](double, double z, double) { return smooth((1.0 - bars(z, 0.4)) / 0.8); }, 0},
    };
    constexpr std::uint32_t kPixels = 64;
    for (const Case& c : cases) {
        Stage s;
        s.add(make_quad(), matte(static_cast<float>(kAlbedo)), scaling(vec3(20.0f)));
        const auto lamp = s.add(make_quad(), make_emitter(vec3(static_cast<float>(kRadiance))),
                                translation({0, static_cast<float>(kHeight), 0}) * rotation_x(kPi) *
                                    scaling(vec3(static_cast<float>(kSide))));
        s.delta.set_spot(lamp, c.spot).set_camera({{0, 3, 0}, {0, 0, 0}, {0, 0, -1}, 2 * 45.0f});
        const Snapshot snapshot = s.commit();
        CHECK(features(*snapshot.state) == (c.spot == SpotDesc{} ? 0u : kFeatureSpots));
        for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
            const auto out = render(*backend, snapshot, settings(kPixels, kPixels, 64, 1));
            const double peak = kAlbedo / kPiD * kRadiance * kSide * kSide / (kHeight * kHeight);
            std::vector<double> errors;
            for (std::uint32_t py = 0; py < kPixels; ++py)
                for (std::uint32_t px = 0; px < kPixels; ++px) {
                    double expected = 0;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i) {
                            const double x = ((px + (i + 0.5) / 4) / kPixels * 2 - 1) * 3 / kHeight;
                            const double z = ((py + (j + 0.5) / 4) / kPixels * 2 - 1) * 3 / kHeight;
                            const double cosine = 1 / std::sqrt(1 + x * x + z * z);
                            expected += std::pow(cosine, 4) * c.shape(x, z, cosine) / 16;
                        }
                    errors.push_back(std::abs(static_cast<double>(out.linear[py * kPixels + px].x) / peak - expected));
                }
            std::sort(errors.begin(), errors.end());
            const auto last = static_cast<std::size_t>(static_cast<double>(errors.size()) * (1 - c.edges)) - 1;
            near(std::string(c.name) + ", worst error, " + backend->name(), errors[last], 0, 0.02);
        }
        check_parity(c.name, snapshot, settings(kPixels, kPixels, 16, 1), 0.002);
    }
}

// Under a lamp that is large and near, scattered rays find about as much of the light as light samples do. If only one
// of the two knew the shape, this would show.
void test_large_spot() {
    std::printf("large spots\n");
    constexpr double kHeight = 1.0, kLamp = 2.0, kAlbedo = 0.5;
    const SpotDesc spot{.beam_angle_deg = 60, .falloff_angle_deg = 120, .curve = {1.0f, 0.5f, 0.5f}};
    const auto shape = [](double c) {
        const double t = std::clamp((c - 0.5) / (std::cos(kPiD / 6) - 0.5), 0.0, 1.0), x = std::acos(c) / (kPiD / 4);
        return t * t * (3 - 2 * t) * (x < 1 ? 1 - 0.5 * x : 0.5);
    };
    Stage s;
    s.add(make_quad(), matte(static_cast<float>(kAlbedo)), scaling(vec3(20.0f)));
    const auto lamp = s.add(make_quad(), make_emitter(vec3(10.0f)),
                            translation({0, static_cast<float>(kHeight), 0}) * rotation_x(kPi) * scaling(vec3(static_cast<float>(kLamp))));
    s.delta.set_spot(lamp, spot).set_camera({{0, 0.9f, 0}, {0, 0, 0}, {0, 0, -1}, 90.0f});
    const Snapshot floor = s.commit();
    const auto light_at = [&](double x, double z) {
        double sum = 0;
        const int n = 64;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const double dx = ((i + 0.5) / n - 0.5) * kLamp - x, dz = ((j + 0.5) / n - 0.5) * kLamp - z;
                const double d2 = dx * dx + dz * dz + kHeight * kHeight, c = kHeight / std::sqrt(d2);
                sum += shape(c) * c * c / d2;
            }
        return kAlbedo / kPiD * 10 * sum * kLamp * kLamp / (n * n);
    };
    constexpr std::uint32_t kPixels = 16;
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, floor, settings(kPixels, kPixels, 1024, 1));
        double worst = 0;
        for (std::uint32_t y = 0; y < kPixels; ++y)
            for (std::uint32_t x = 0; x < kPixels; ++x) {
                const double expected = light_at(((x + 0.5) / kPixels * 2 - 1) * 0.9, ((y + 0.5) / kPixels * 2 - 1) * 0.9);
                worst = std::max(worst, std::abs(static_cast<double>(out.linear[y * kPixels + x].x) / expected - 1));
            }
        near(std::string("worst error on the floor, ") + backend->name(), worst, 0, 0.02);
    }
    // The lamp itself, seen from below: darker towards the edges of the picture.
    s.delta.set_camera({{0, 0.5f, 0}, {0, 1, 0}, {0, 0, 1}, 80.0f});
    const Snapshot above = s.commit();
    const CameraBasis basis = camera_basis(above.state->camera, 64, 64);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, above, settings(64, 64, 64, 0));
        double worst = 0;
        for (std::uint32_t i = 0; i < 64 * 64; ++i) {
            const Vec3 d = camera_direction(basis, static_cast<float>(i % 64) + 0.5f, static_cast<float>(i / 64) + 0.5f, 64, 64);
            worst = std::max(worst, std::abs(static_cast<double>(out.linear[i].x) - 10 * shape(static_cast<double>(d.y))));
        }
        near(std::string("worst error of the lamp, ") + backend->name(), worst / 10, 0, 0.005);
    }
    check_parity("large spot", floor, settings(48, 48, 64, 6), 0.01);

    // A beam in fog and everything else at once: only that both backends agree.
    Stage all;
    add_things(all);
    const auto beam = all.add(make_quad(), make_emitter(vec3(300.0f)), translation({0, 3, 1}) * rotation_x(kPi) * scaling(vec3(0.3f)));
    all.delta.set_spot(beam, {.beam_angle_deg = 30, .falloff_angle_deg = 60, .gobo_period = 0.2f, .gobo_softness = 0.5f});
    FogDesc fog{};
    fog.density = 0.05f;
    fog.scatter_albedo = vec3(0.9f);
    fog.height_falloff = 0.5f;
    all.delta.set_fog(fog).set_environment_map(hot_map()).set_sun(large_sun());
    check_parity("fog, map, sun and a spot", all.commit(), settings(96, 54, 32, 6), 0.01);
}

// --- Interface -------------------------------------------------------------------------------

void test_interface() {
    std::printf("interface\n");
    const auto rejects = [](const std::function<void(Stage&, Handle<MaterialDesc>)>& edit) {
        Stage s;
        const auto lamp = s.material(make_emitter(vec3(1.0f)));
        edit(s, lamp);
        return test::throws([&] { s.commit(); });
    };
    CHECK(!rejects([](Stage& s, auto) { s.delta.set_sun({}); }));
    for (SunDesc bad : {SunDesc{.direction = {0, 0, 0}}, SunDesc{.direction = {NAN, 1, 0}}, SunDesc{.angular_diameter_deg = 0},
                        SunDesc{.angular_diameter_deg = 181}, SunDesc{.radiance = {-1, 0, 0}}, SunDesc{.radiance = vec3(INFINITY)}})
        CHECK(rejects([&](Stage& s, auto) { s.delta.set_sun(bad); }));
    CHECK(!rejects([](Stage& s, auto lamp) { s.delta.set_spot(lamp, {.beam_angle_deg = 0, .falloff_angle_deg = 20}); }));
    for (const SpotDesc& bad : {SpotDesc{.beam_angle_deg = 50, .falloff_angle_deg = 40}, SpotDesc{.falloff_angle_deg = 181},
                                SpotDesc{.beam_angle_deg = 0, .falloff_angle_deg = 0}, SpotDesc{.curve = {1.0f}},
                                SpotDesc{.curve = std::vector<float>(33, 1.0f)}, SpotDesc{.curve = {0.0f, 1.5f}},
                                SpotDesc{.gobo_period = -1}, SpotDesc{.gobo_period = NAN}, SpotDesc{.gobo_open = 1.0f},
                                SpotDesc{.gobo_softness = 2.0f}, SpotDesc{.gobo_angle_deg = INFINITY}})
        CHECK(rejects([&](Stage& s, auto lamp) { s.delta.set_spot(lamp, bad); }));
    CHECK(rejects([](Stage& s, auto) { s.delta.set_spot(s.session.reserve_material(), {.beam_angle_deg = 10}); }));

    // A spot outlives other edits of its material until a default one takes it away.
    Stage s;
    const auto lamp = s.add(make_quad(), make_emitter(vec3(1.0f)), identity());
    s.delta.set_spot(lamp, {.beam_angle_deg = 10, .falloff_angle_deg = 20});
    const Snapshot first = s.commit();
    s.delta.set_material(lamp, make_emitter(vec3(2.0f)));
    const Snapshot second = s.commit();
    CHECK(features(*first.state) == kFeatureSpots && features(*second.state) == kFeatureSpots);
    const Snapshot third = s.session.commit(SceneDelta().set_spot(lamp, {}));
    CHECK(features(*third.state) == 0 && has(third.dirty, DirtyBits::Material) && !same_world(*second.state, *third.state));
    CHECK(!same_world(*third.state, *s.session.commit(SceneDelta().set_sun({})).state));

    // The fast mode draws the sun: through the open side of the box it adds much light. How much is right is checked by
    // test_fast_cinema_parity.cpp.
    Program plain = make_builtin_scene("cornell"), sunny = make_builtin_scene("cornell");
    auto fast = settings(64, 36, 1, 4);
    fast.mode = hal::RenderMode::kFast;
    CHECK(relative_l1(render(*metal, sunny.session.commit(SceneDelta().set_sun({.direction = {0, 0.5f, 1}})), fast),
                      render(*metal, plain.session.current(), fast)) > 0.5);
}

}  // namespace

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    test_sky_table();
    test_sun_arithmetic();
    test_map_against_emitter();
    test_map_noise();
    test_sun_penumbra();
    test_sun_seen();
    test_sun_against_emitter();
    test_all_lights_add_up();
    test_spots();
    test_large_spot();
    test_interface();
    return test::finish();
}
