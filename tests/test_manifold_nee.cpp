// Light samples by way of mirrors: the search against many starts of Newton's method, densities against finite
// differences, images against plain path tracing, the noise that goes away, and the bits of images that have nothing to do
// with it.
#include "test_util.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>

#include "core/manifold.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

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
MaterialDesc metal_of(float roughness) { return make_material({0.95f, 0.8f, 0.5f}, roughness, 1.0f); }

hal::RenderConfig settings(std::uint32_t size, std::uint32_t spp, std::uint32_t max_bounces, bool mirrors) {
    hal::RenderConfig c;
    c.width = c.height = size;
    c.spp = spp;
    c.max_bounces = max_bounces;
    c.manifold_nee = mirrors;
    return c;
}

hal::RenderOutput render(hal::RenderBackend& backend, const Snapshot& snapshot, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.upload_snapshot(snapshot);
    backend.render(config, out);
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0);
    return out;
}

bool same_image(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    return a.linear.size() == b.linear.size() &&
           std::memcmp(a.linear.data(), b.linear.data(), a.linear.size() * sizeof(Vec3)) == 0 &&
           a.stats.path_rays == b.stats.path_rays && a.stats.shadow_rays == b.stats.shadow_rays;
}

// --- The search ------------------------------------------------------------------------------

using Random = std::mt19937;
float uniform(Random& r, float low, float high) { return std::uniform_real_distribution<float>(low, high)(r); }
Vec3 random_vector(Random& r, float size) {
    return {uniform(r, -size, size), uniform(r, -size, size), uniform(r, -size, size)};
}

// Around the origin, facing up, with edges of about one and normals that turn by up to about `bend`.
CurvedTriangle random_triangle(Random& r, float bend) {
    const Vec3 v0 = vec3(-0.4f, 0, 0.3f) + random_vector(r, 0.2f), v1 = vec3(0.5f, 0, 0.3f) + random_vector(r, 0.2f),
               v2 = vec3(0, 0, -0.5f) + random_vector(r, 0.2f);
    const Vec3 up = normalize(cross(v1 - v0, v2 - v0));
    const auto normal = [&] { return normalize(up + random_vector(r, bend)); };
    const Vec3 n0 = normal();
    if (bend == 0) return {v0, v1 - v0, v2 - v0, normalize(up + random_vector(r, 0.4f)), vec3(0.0f), vec3(0.0f)};  // tilted, but flat
    return {v0, v1 - v0, v2 - v0, n0, normal() - n0, normal() - n0};
}
// Light that some point of the triangle reflects, more or less.
MirrorQuery random_query(Random& r, const CurvedTriangle& t) {
    const float b1 = uniform(r, 0, 1), b2 = uniform(r, 0, 1 - b1);
    const Vec3 on = t.v0 + t.e1 * b1 + t.e2 * b2, n = normalize(t.n0 + t.n1 * b1 + t.n2 * b2);
    const Vec3 to_eye = normalize(n + random_vector(r, 0.7f));
    const Vec3 to_light = normalize(n * (2 * dot(n, to_eye)) - to_eye + random_vector(r, 0.05f));
    const bool far = uniform(r, 0, 1) < 0.5f;
    return {on + to_eye * uniform(r, 0.5f, 6), far ? to_light : on + to_light * uniform(r, 0.5f, 6), far};
}

using Points = std::vector<Vec2>;
Points search(const CurvedTriangle& t, const MirrorQuery& q, int& parts, Vec2 slope = {0, 0}) {
    Points found;
    const MirrorPatch patch = mirror_patch(t, slope.x, slope.y);
    for (std::uint32_t node = 1; node != 0; ++parts) {
        MirrorSolution s = next_mirror(patch, q, node);
        node = s.node;
        if (s.found) s = settle_mirror(patch, q, s);
        if (s.found) found.push_back(vec2(s.b1, s.b2));
    }
    return found;
}
// From a grid of starts. Leaves out what is within `margin` of the border, where rounding decides.
Points many_starts(const CurvedTriangle& t, const MirrorQuery& q, float margin) {
    Points found;
    const MirrorPatch patch = mirror_patch(t, 0, 0);
    constexpr int kGrid = 14;
    for (int i = 0; i < kGrid; ++i)
        for (int j = 0; i + j < kGrid; ++j) {
            float b1 = (static_cast<float>(i) + 0.3f) / kGrid, b2 = (static_cast<float>(j) + 0.3f) / kGrid, step = 1;
            for (int k = 0; k < 30 && step > 1e-7f && std::abs(b1) < 3 && std::abs(b2) < 3; ++k) {
                const MirrorResidual r = mirror_residual(patch, q, b1, b2);
                const float det = r.x1 * r.y2 - r.x2 * r.y1;
                const float d1 = (r.x2 * r.y - r.y2 * r.x) / det, d2 = (r.y1 * r.x - r.x1 * r.y) / det;
                b1 += d1;
                b2 += d2;
                step = std::max(std::abs(d1), std::abs(d2));
            }
            if (!(step < 1e-5f) || b1 < margin || b2 < margin || b1 + b2 > 1 - margin) continue;
            if (std::none_of(found.begin(), found.end(), [&](Vec2 p) { return std::hypot(p.x - b1, p.y - b2) < 1e-3f; }))
                found.push_back(vec2(b1, b2));
        }
    return found;
}

void test_search() {
    std::printf("search against many starts of Newton's method\n");
    Random r(7);
    int solutions = 0, missed = 0, doubled = 0, several = 0, parts = 0, pruned_wrongly = 0, cases = 0, pruned = 0;
    for (float bend : {0.0f, 0.03f, 0.2f, 0.5f, 0.9f})
        for (int i = 0; i < 1500; ++i) {
            const CurvedTriangle t = random_triangle(r, bend);
            const MirrorQuery q = random_query(r, t);
            if (!usable_mirror(t) || !faces_light(t, q, normalize(t.v0 - q.from))) continue;
            ++cases;
            const Points mine = search(t, q, parts), theirs = many_starts(t, q, 1e-3f);
            for (Vec2 p : theirs)
                missed += std::none_of(mine.begin(), mine.end(), [&](Vec2 s) { return std::hypot(p.x - s.x, p.y - s.y) < 2e-3f; });
            for (std::size_t a = 0; a < mine.size(); ++a)
                for (std::size_t b = 0; b < a; ++b) doubled += std::hypot(mine[a].x - mine[b].x, mine[a].y - mine[b].y) < 1e-5f;
            solutions += static_cast<int>(theirs.size());
            several += mine.size() > 1;

            MirrorNode node{};
            node.low = node.normal_low = vec3(INFINITY);
            node.high = node.normal_high = vec3(-INFINITY);
            for (Vec2 b : {vec2(0, 0), vec2(1, 0), vec2(0, 1)}) {
                const Vec3 p = t.v0 + t.e1 * b.x + t.e2 * b.y, n = t.n0 + t.n1 * b.x + t.n2 * b.y;
                node.low = {std::min(node.low.x, p.x), std::min(node.low.y, p.y), std::min(node.low.z, p.z)};
                node.high = {std::max(node.high.x, p.x), std::max(node.high.y, p.y), std::max(node.high.z, p.z)};
                node.normal_low = {std::min(node.normal_low.x, n.x), std::min(node.normal_low.y, n.y), std::min(node.normal_low.z, n.z)};
                node.normal_high = {std::max(node.normal_high.x, n.x), std::max(node.normal_high.y, n.y), std::max(node.normal_high.z, n.z)};
            }
            const bool kept = may_reflect(node, q, normalize(t.v0 - q.from), 0.0f);
            pruned += !kept;
            for (Vec2 b : mine)  // half vectors opposite to the normal do not count
                pruned_wrongly += !kept && mirror_density_at(mirror_density(t, b.x, b.y, q.from,
                                                                            q.far ? q.light : normalize(q.light - (t.v0 + t.e1 * b.x + t.e2 * b.y)),
                                                                            kSmoothMirror), 0.0f) > 0.0f;
        }
    std::printf("  %d triangles, %d solutions, %d with several, %.2f parts each; missed %d, doubled %d\n", cases, solutions,
                several, static_cast<double>(parts) / cases, missed, doubled);
    std::printf("  boxes rule out %.1f%%, %d of them wrongly\n", 100.0 * pruned / cases, pruned_wrongly);
    CHECK(solutions > 1000 && several > 10);
    CHECK(missed == 0 && doubled == 0 && pruned_wrongly == 0);
}

// The density is that of the light sample, or of the offset, over how far the way to the mirror turns when it changes.
void test_density() {
    std::printf("densities against finite differences\n");
    Random r(11);
    double worst = 0;
    int count = 0;
    for (int i = 0; i < 6000; ++i) {
        const CurvedTriangle t = random_triangle(r, 0.15f);
        const MirrorQuery q = random_query(r, t);
        const bool rough = i % 2 != 0;
        const float width = rough ? 0.1f : kSmoothMirror;
        const Vec2 offset = rough ? vec2(uniform(r, -0.15f, 0.15f), uniform(r, -0.15f, 0.15f)) : vec2(0, 0);
        if (!usable_mirror(t)) continue;
        const auto direction = [&](Vec2 slope, Vec3 light, Vec2& at) {
            int parts = 0;
            const Points p = search(t, {q.from, light, q.far}, parts, slope);
            if (p.size() != 1) return vec3(0.0f);
            at = p[0];
            return normalize(t.v0 + t.e1 * at.x + t.e2 * at.y - q.from);
        };
        Vec2 at, other;
        const Vec3 d = direction(offset, q.light, at);
        if (is_black(d) && d == vec3(0.0f)) continue;
        const Vec3 on = t.v0 + t.e1 * at.x + t.e2 * at.y, to_light = q.far ? q.light : q.light - on, wi = normalize(to_light);
        const float distance = length(to_light), h = 4e-3f;
        const double density = static_cast<double>(
            mirror_density_at(mirror_density(t, at.x, at.y, q.from, wi, width), q.far ? 0.0f : 1.0f / distance));
        if (!(density > 0)) continue;
        // Central differences of the direction in two ways.
        const Frame f = make_frame(wi);
        Vec3 change[2];
        bool good = true;
        for (int k = 0; k < 2; ++k) {
            const Vec3 aside = (k == 0 ? f.s : f.t) * h;
            const Vec2 tilt = k == 0 ? vec2(h, 0) : vec2(0, h);
            const auto moved = [&](float sign) {
                const Vec3 light = q.far ? normalize(q.light + aside * sign) : q.light + aside * (sign * distance);
                const Vec3 m = rough ? direction(offset + tilt * sign, q.light, other) : direction(offset, light, other);
                good = good && !(m == vec3(0.0f));
                return m;
            };
            const Vec3 plus = moved(1);
            change[k] = (plus - moved(-1)) / (2 * h);
        }
        const double turn = static_cast<double>(length(cross(change[0], change[1])));
        if (!good || turn < 1e-3 || turn > 1.0) continue;  // folds, where differences say little
        const double expected = (rough ? static_cast<double>(mirror_slope_pdf(offset.x, offset.y, width)) : 1.0) / turn;
        worst = std::max(worst, std::abs(density / expected - 1));
        ++count;
        if (std::abs(density / expected - 1) > 0.05) std::printf("  %s %s: %g, expected %g\n", rough ? "rough" : "smooth", q.far ? "sun" : "lamp", density, expected);
    }
    std::printf("  %d densities, largest difference %.2f%%\n", count, 100 * worst);
    CHECK(count > 500 && worst < 0.05);
}

// --- Images ----------------------------------------------------------------------------------

SunDesc sun_of(float degrees, float brightness) {  // the light on a surface does not depend on the size
    const float half = std::sin(degrees * kPi / 720.0f);
    return {{0.75f, 0.6f, 0.35f}, degrees, vec3(brightness / (4 * kPi * half * half)), true};
}
enum class Light { kSun, kLamp, kBoth };

// A ball in front of a matt wall and floor; the camera sees where it throws the light.
struct Setup {
    MaterialDesc ball = metal_of(0.1f);
    Light light = Light::kSun;
    float sun_degrees = 2.0f, lamp_size = 0.02f;
    bool fog = false, sky = false, pane = false;
    MaterialDesc ground = matte(0.7f);
    int detail = 3;      // of the ball
    std::uint32_t plain_spp = 4096;  // that plain path tracing needs to find the light at all
    bool box = false;    // instead of the ball, or
    bool dish = false;   // a hollow mirror
    bool aside = false;  // look past the ball, whose own highlights are not what this is about
};
// A hollow mirror that opens upwards, which has several solutions and folds between them.
Mesh make_dish() {
    constexpr std::uint32_t kSide = 16;
    Mesh m;
    for (std::uint32_t j = 0; j <= kSide; ++j)
        for (std::uint32_t i = 0; i <= kSide; ++i) {
            const float x = 2.0f * static_cast<float>(i) / kSide - 1, z = 2.0f * static_cast<float>(j) / kSide - 1;
            m.positions.push_back({x, 0.35f * (x * x + z * z), z});
            m.normals.push_back(normalize(vec3(-0.7f * x, 1, -0.7f * z)));
        }
    for (std::uint32_t j = 0; j < kSide; ++j)
        for (std::uint32_t i = 0; i < kSide; ++i) {
            const std::uint32_t a = j * (kSide + 1) + i, b = a + 1, c = a + kSide + 1, d = c + 1;
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        }
    return m;
}
Snapshot build(const Setup& s) {
    Stage stage;
    stage.add(make_quad(), s.ground, scaling({8, 1, 8}));
    stage.add(make_quad(), matte(0.6f), translation({-2, 0, 0}) * rotation_z(-kPi / 2) * scaling({8, 1, 8}));
    if (s.dish) stage.add(make_dish(), s.ball, translation({0, 0.3f, 0}) * rotation_z(0.35f) * scaling({0.7f, 0.7f, 0.6f}));
    else if (s.box) {
        Mesh box = make_box();
        box.normals.clear();
        stage.add(std::move(box), s.ball, translation({0, 0.8f, 0}) * rotation_y(0.4f) * rotation_z(0.2f));
    } else stage.add(make_sphere(s.detail), s.ball, translation({0, 0.8f, 0}) * scaling({0.7f, 0.5f, 0.6f}));
    if (s.pane) {
        MaterialDesc glass = make_glass(1.5f);
        glass.thin = 1;
        stage.add(make_box(), glass, translation({-1, 0.9f, 0.3f}) * scaling({0.02f, 1.2f, 0.8f}));
    }
    if (s.light != Light::kLamp) stage.delta.set_sun(sun_of(s.sun_degrees, 3.0f));
    if (s.light != Light::kSun)
        stage.add(make_sphere(1), make_emitter(vec3(1.2f / (s.lamp_size * s.lamp_size))),
                  translation({1.2f, 2.2f, 0.9f}) * scaling(vec3(s.lamp_size)));
    if (s.sky) stage.delta.set_environment_map(make_sky({}, 64, 32));
    if (s.fog) {
        FogDesc fog{};
        fog.density = 0.1f;
        fog.height_falloff = 0.4f;
        fog.scatter_albedo = {0.8f, 0.8f, 0.8f};
        stage.delta.set_fog(fog);
    }
    if (s.aside) stage.delta.set_camera({{-0.9f, 1.7f, 2.6f}, {-2, 0.4f, -0.3f}, {0, 1, 0}, 34.0f});
    else stage.delta.set_camera({{2.2f, 2.0f, 3.2f}, {-1.0f, 0.5f, 0}, {0, 1, 0}, 45.0f});
    return stage.commit();
}
MaterialDesc coated() {
    MaterialDesc m = make_material({0.1f, 0.3f, 0.6f}, 0.5f);
    m.clearcoat = 1;
    m.clearcoat_roughness = 0.12f;
    return m;
}

std::vector<std::pair<const char*, Setup>> setups() {
    std::vector<std::pair<const char*, Setup>> all;
    // With fewer samples there are parts of the image where plain paths meet the light in the mirror too rarely to know it.
    all.push_back({"metal, sun", {.plain_spp = 32768}});
    all.push_back({"metal, lamp", {.light = Light::kLamp, .lamp_size = 0.05f}});
    all.push_back({"metal, sun, lamp, sky", {.light = Light::kBoth, .lamp_size = 0.05f, .sky = true, .plain_spp = 16384}});
    all.push_back({"smooth glass, sun", {.ball = make_glass(1.5f, {40, 20, 10}), .sun_degrees = 3.5f, .plain_spp = 32768}});
    all.push_back({"smooth glass, lamp", {.ball = make_glass(1.5f, {4, 2, 1}), .light = Light::kLamp, .lamp_size = 0.05f}});
    all.push_back({"coat, sun, fog", {.ball = coated(), .fog = true}});
    all.push_back({"metal, sun, a pane, glossy floor", {.pane = true, .ground = make_material(vec3(0.6f), 0.35f)}});
    all.push_back({"a coated box without normals, sun, lamp", {.ball = coated(), .light = Light::kBoth, .lamp_size = 0.05f, .box = true}});
    all.push_back({"dish, sun", {.dish = true}});
    all.push_back({"dish, lamp", {.light = Light::kLamp, .lamp_size = 0.05f, .plain_spp = 32768, .dish = true}});
    return all;
}

// Most of the time goes here, so it is in two halves, which another machine can take at the same time.
void test_unbiased(bool second) {
    std::printf("the same mean as without\n");
    constexpr int kSize = 48;
    constexpr std::uint32_t kFirstHalf = 3;
    const auto all = setups();
    for (std::uint32_t i = second ? kFirstHalf : 0; i < (second ? all.size() : kFirstHalf); ++i) {
        const auto& [name, setup] = all[i];
        const std::uint32_t seed = i;  // others for every scene, or they would all err in the same direction
        const Snapshot snapshot = build(setup);
        metal->upload_snapshot(snapshot);
        const auto plain = test::replicate_backend(*metal, settings(kSize, setup.plain_spp, 4, false), 16, 100 + 1000 * seed);
        const auto mirrored = test::replicate_backend(*metal, settings(kSize, 4096, 4, true), 16, 500 + 1000 * seed);
        test::compare(std::string("  ") + name, kSize, kSize, mirrored, plain);
    }
    if (!second) return;
    // The CPU on its own, against the GPU.
    const Snapshot snapshot = build({.light = Light::kBoth, .lamp_size = 0.05f, .aside = true});
    metal->upload_snapshot(snapshot);
    cpu->upload_snapshot(snapshot);
    test::compare("  metal, sun and lamp: cpu with, metal without", 24, 24,
                  test::replicate_backend(*cpu, settings(24, 256, 4, true), 16, 90000),
                  test::replicate_backend(*metal, settings(24, 4096, 4, false), 32, 91000));
}

// A patch of the floor that gets all of its light from a flat mirror on the left. A board hides the light itself. What is on
// the way counts the same for every kind of sample.
enum class OnTheWay { kNothing, kPane, kVeil };
Snapshot detour(const MaterialDesc& mirror, bool sun, OnTheWay what) {
    const Vec3 to_light = normalize(vec3(0.78f, 0.62f, 0));  // from the mirror, at a height of 1.6
    Stage stage;
    stage.add(make_quad(), matte(0.7f), scaling({1, 1, 1}));
    stage.add(make_box(), mirror, translation({-2.5f, 1.6f, 0}) * scaling({1, 3, 3}));
    stage.add({{{1, -1, 3}, {1, 3.3f, 3}, {1, 3.3f, -3}, {1, -1, -3}}, {}, {0, 1, 2, 0, 2, 3}}, matte(0), identity());
    if (what == OnTheWay::kPane) {  // from the mirror to the light
        MaterialDesc glass = make_glass(1.5f);
        glass.thin = 1;
        stage.add(make_box(), glass, translation({-0.6f, 2.45f, 0}) * scaling({2, 0.02f, 3}));
    } else if (what == OnTheWay::kVeil) {  // a single triangle, half there, that light has to pass twice
        MaterialDesc half = matte(0);
        half.opacity = 0.5f;
        stage.add({{{-1, -6, 0}, {-1, 6, 8}, {-1, 6, -8}}, {}, {0, 1, 2}}, half, identity());
    }
    if (sun) {
        SunDesc s = sun_of(3.5f, 3.0f);
        s.direction = to_light;
        stage.delta.set_sun(s);
    } else {
        stage.add(make_sphere(1), make_emitter(vec3(1000.0f)), translation(vec3(-2, 1.6f, 0) + to_light * 4.5f) * scaling(vec3(0.1f)));
    }
    stage.delta.set_camera({{0, 1.2f, 1.2f}, {0, 0, 0}, {0, 1, 0}, 10.0f});
    return stage.commit();
}
void test_what_is_on_the_way() {
    std::printf("panes and holes on the way\n");
    // Scattered rays spend bounces on panes, light samples do not, so there have to be enough.
    std::uint32_t seed = 200000;
    for (const bool glass : {false, true})
        for (const bool sun : {true, false})
            for (const OnTheWay what : {OnTheWay::kNothing, OnTheWay::kPane, OnTheWay::kVeil}) {
                const Snapshot snapshot = detour(glass ? make_glass(1.5f, vec3(40)) : metal_of(0.1f), sun, what);
                const std::string name = std::string(glass ? "  smooth glass, " : "  metal, ") + (sun ? "sun" : "lamp") +
                                         (what == OnTheWay::kPane ? ", a pane" : what == OnTheWay::kVeil ? ", a veil" : "");
                metal->upload_snapshot(snapshot);
                cpu->upload_snapshot(snapshot);
                const auto plain = test::replicate_backend(*metal, settings(24, glass ? 32768 : 8192, 6, false), 16, seed);
                test::compare(name, 24, 24, test::replicate_backend(*metal, settings(24, 1024, 6, true), 16, seed + 100), plain);
                test::compare(name + ", cpu", 24, 24, test::replicate_backend(*cpu, settings(24, 64, 6, true), 16, seed + 200), plain);
                seed += 1000;
            }
}

struct Noise {
    double mean = 0, mse = 0, peak = 0, ms = 0;  // peak: largest pixel over the mean of the image
};
Noise noise(const Snapshot& snapshot, const hal::RenderConfig& base, const test::Image& truth, int count) {
    Noise n;
    metal->upload_snapshot(snapshot);
    for (int i = 0; i < count; ++i) {
        hal::RenderConfig c = base;
        c.seed = 40 + static_cast<std::uint32_t>(i);
        hal::RenderOutput out;
        metal->render(c, out);
        CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0);
        const test::Image image = test::to_image(out);
        double sum = 0, truth_sum = 0, square = 0, peak = 0;
        for (std::size_t k = 0; k < image.size(); ++k) {
            sum += image[k];
            truth_sum += truth[k];
            square += (image[k] - truth[k]) * (image[k] - truth[k]);
            peak = std::max(peak, image[k] - truth[k]);
        }
        const double size = static_cast<double>(image.size());
        n.mean += sum / size / count;
        n.mse += square / size / count;
        n.peak = std::max(n.peak, peak / (truth_sum / size));
        n.ms += out.stats.trace_ms / count;
    }
    return n;
}

// The tree leaves out no solution, and nearly everything else.
void test_tree() {
    std::printf("the tree against every triangle\n");
    Random r(5);
    for (const bool dish : {false, true}) {
        const Snapshot snapshot = build({.light = Light::kBoth, .dish = dish});
        const DrawList list = build_draw_list(*snapshot.state);
        const SkyLights sky = build_sky_lights(*snapshot.state, list, {});
        const MirrorScene m = build_mirrors(*snapshot.state, list, sky);
        CHECK(m.nodes.size() == count_mirrors(*snapshot.state, list, sky).nodes && m.nodes.size() == 2 * m.triangles.size() - 1);
        int all = 0, by_tree = 0, several = 0, parts = 0;
        std::size_t reached = 0;
        constexpr int kPoints = 2000;
        for (int i = 0; i < kPoints; ++i) {
            const bool wall = i % 2 != 0, sun = i % 4 < 2;
            const float a = uniform(r, 0.05f, 2), b = uniform(r, -2, 2);
            const Vec3 from = wall ? vec3(-2, a, b) : vec3(2 * a - 2, 0, b), ng = wall ? vec3(1, 0, 0) : vec3(0, 1, 0);
            const MirrorQuery q{from, sun ? sky.sun_direction : vec3(1.2f, 2.2f, 0.9f), sun};
            const Sample2 slope = sample_mirror_slope({uniform(r, 0, 1), uniform(r, 0, 1)});
            const auto solutions = [&](const MirrorTriangle& t) {
                if (!faces_light(t.shape, q, ng)) return 0;
                int count = 0;
                for (Vec2 at : search(t.shape, q, parts, vec2(slope.x * t.width, slope.y * t.width))) {
                    const Vec3 on = t.shape.v0 + t.shape.e1 * at.x + t.shape.e2 * at.y;
                    const Vec3 density = mirror_density(t.shape, at.x, at.y, from, sun ? q.light : normalize(q.light - on), t.width);
                    count += dot(ng, on - from) > 0 && !(density == vec3(0.0f));
                }
                return count;
            };
            int here = 0;
            for (const MirrorTriangle& t : m.triangles) here += solutions(t);
            all += here;
            several += here > 1;
            for (std::uint32_t k = 0; k < m.nodes.size();) {
                const MirrorNode& node = m.nodes[k];
                if (!may_reflect(node, q, ng, std::hypot(slope.x, slope.y))) {
                    k = node.skip;
                    continue;
                }
                ++k;
                reached += node.count;
                for (std::uint32_t j = 0; j < node.count; ++j) by_tree += solutions(m.triangles[node.first + j]);
            }
        }
        const double share = static_cast<double>(reached) / (kPoints * static_cast<double>(m.triangles.size()));
        std::printf("  %-4s %d solutions, %d by the tree, %d points with several, %.2f%% of %zu triangles looked at\n",
                    dish ? "dish" : "ball", all, by_tree, several, 100 * share, m.triangles.size());
        CHECK(all > 100 && by_tree == all);
        CHECK(share < 0.1 && (!dish || several > 10));
    }
}

// The real sun and polished surfaces: what plain path tracing leaves as bright dots.
void test_noise() {
    std::printf("noise under the sun of 0.53 degrees, and of a small lamp\n");
    const std::pair<const char*, Setup> cases[] = {
        {"polished metal, sun", {.ball = metal_of(0.03f), .sun_degrees = 0.53f, .aside = true}},
        {"smooth glass, wide sun", {.ball = make_glass(1.5f, {40, 40, 40}), .sun_degrees = 2.0f, .detail = 5, .aside = true}},
        {"dish, sun", {.ball = metal_of(0.03f), .sun_degrees = 0.53f, .dish = true, .aside = true}},
        {"polished metal, small lamp", {.ball = metal_of(0.03f), .light = Light::kLamp, .lamp_size = 0.01f, .aside = true}},
    };
    constexpr std::uint32_t kSize = 96;
    for (const auto& [name, setup] : cases) {
        const Snapshot snapshot = build(setup);
        hal::RenderConfig reference = settings(kSize, 8192, 2, true);
        reference.seed = 7;
        const test::Image truth = test::to_image(render(*metal, snapshot, reference));
        const Noise plain = noise(snapshot, settings(kSize, 256, 2, false), truth, 8);
        const Noise mirrored = noise(snapshot, settings(kSize, 256, 2, true), truth, 8);
        std::printf("  %-28s mean %.4f vs %.4f, MSE %.3g vs %.3g (%.0fx), brightest %.1f vs %.1f, ms %.1f vs %.1f\n", name,
                    mirrored.mean, plain.mean, mirrored.mse, plain.mse, plain.mse / mirrored.mse, mirrored.peak, plain.peak,
                    mirrored.ms, plain.ms);
        CHECK(mirrored.mse * 10 < plain.mse);
        CHECK(mirrored.peak * 5 < plain.peak);
    }
}

void test_parity() {
    std::printf("cpu and metal\n");
    for (const auto& [name, setup] : setups()) {
        const Snapshot snapshot = build(setup);
        const auto a = render(*metal, snapshot, settings(48, 16, 4, true)), b = render(*cpu, snapshot, settings(48, 16, 4, true));
        double difference = 0, total = 0;
        std::size_t apart = 0;
        for (std::size_t i = 0; i < a.linear.size(); ++i) {
            const double d = static_cast<double>(max_magnitude(a.linear[i] - b.linear[i]));
            apart += d > 1e-2 * static_cast<double>(max_component(b.linear[i])) + 1e-6;
            difference += d;
            total += static_cast<double>(max_component(b.linear[i]));
        }
        std::printf("  %-36s relative L1 %.2e, %zu of %zu pixels differ by more than 1%%, shadow rays %llu and %llu\n", name,
                    difference / total, apart, a.linear.size(), static_cast<unsigned long long>(a.stats.shadow_rays),
                    static_cast<unsigned long long>(b.stats.shadow_rays));
        CHECK(difference / total < 1e-2);
        CHECK(apart * 50 < a.linear.size());
    }
}

// Without anything to do for it, the switch does not change a bit.
void test_nothing_to_do() {
    std::printf("scenes without mirrors or small lights\n");
    const std::pair<const char*, Setup> cases[] = {
        {"a matt ball", {.ball = matte(0.5f)}},
        {"a large sun", {.sun_degrees = 10.0f}},
        {"a large lamp", {.light = Light::kLamp, .lamp_size = 0.4f}},
    };
    for (const auto& [name, setup] : cases) {
        const Snapshot snapshot = build(setup);
        for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
            const bool same = same_image(render(*backend, snapshot, settings(48, 8, 4, false)), render(*backend, snapshot, settings(48, 8, 4, true)));
            std::printf("  %-14s %-6s %s\n", name, backend->name(), same ? "same" : "DIFFERENT");
            CHECK(same);
        }
    }
    // Using it leaves nothing behind, and a new scene has its own mirrors.
    const Snapshot shiny = build({}), dull = build({.ball = matte(0.5f)});
    const auto before = render(*metal, shiny, settings(48, 8, 4, false)), with = render(*metal, shiny, settings(48, 8, 4, true));
    CHECK(!same_image(before, with));
    CHECK(same_image(before, render(*metal, shiny, settings(48, 8, 4, false))));
    render(*metal, dull, settings(48, 8, 4, true));
    CHECK(same_image(with, render(*metal, shiny, settings(48, 8, 4, true))));
    // Waves of any size give the same paths.
    hal::RenderConfig small = settings(48, 8, 4, true);
    small.max_wave_rays = 1000;
    CHECK(render(*metal, shiny, small).stats.waves > 1);
}

// What reflects well enough, by the narrowest of the lobes that a material really has.
void test_widths() {
    std::printf("widths\n");
    MaterialDesc glass = make_glass(1.5f);
    CHECK(mirror_width(glass) == kSmoothMirror);
    glass.transmission_roughness = 0.15f;
    CHECK(mirror_width(glass) == ggx_alpha(0.15f));
    glass.transmission_roughness = 0.5f;  // where nothing is opaque, its smooth surface and its coat do not count
    CHECK(glass.roughness == 0.0f && glass.specular == 1.0f && mirror_width(glass) == 0.0f);
    glass.clearcoat = 1;
    CHECK(mirror_width(glass) == 0.0f);
    glass.transmission = 0.5f;
    CHECK(mirror_width(glass) == ggx_alpha(0.0f));
}

void test_refusals_and_memory() {
    std::printf("refusals and memory\n");
    hal::RenderConfig fast = settings(32, 1, 4, true);
    fast.mode = hal::RenderMode::kFast;
    CHECK(test::throws([&] { hal::validate(fast); }));

    const Snapshot snapshot = build({});
    const auto estimate = [&](bool mirrors) { return *metal->estimate_memory(settings(256, 16, 4, mirrors), *snapshot.state, {}); };
    const auto off = estimate(false), on = estimate(true);
    std::printf("  estimate %.1f MiB, with mirrors %.1f MiB\n", static_cast<double>(off.total()) / 1048576, static_cast<double>(on.total()) / 1048576);
    CHECK(on.geometry > off.geometry && on.path_state >= off.path_state + 1048576ull * (sizeof(MirrorPath) + sizeof(MirrorJob)));
    CHECK(on.fits());

    // Glossy surfaces that no small light can use cost nothing, neither in the estimate nor against the budget.
    const Snapshot unused = build({.sun_degrees = 10.0f, .sky = true});
    const auto none = [&](bool mirrors) { return metal->estimate_memory(settings(256, 16, 4, mirrors), *unused.state, {})->total(); };
    std::printf("  without a light for them %.1f and %.1f MiB\n", static_cast<double>(none(false)) / 1048576, static_cast<double>(none(true)) / 1048576);
    CHECK(none(false) == none(true));

    // A budget that is enough only without them. What the process holds already would count, too.
    metal.reset();
    const char* old = std::getenv("SORA_MAX_GPU_MIB");
    const std::string saved = old ? old : "";
    setenv("SORA_MAX_GPU_MIB", std::to_string(off.total() / 1048576 + 40).c_str(), 1);
    {
        const auto small = hal::make_metal_backend();
        hal::RenderOutput out;
        small->upload_snapshot(snapshot);
        small->render(settings(256, 16, 4, false), out);
        const test::Image before = test::to_image(out);
        CHECK(test::throws([&] { small->render(settings(256, 16, 4, true), out); }));
        small->render(settings(256, 16, 4, false), out);  // still works
        CHECK(test::to_image(out) == before);
        small->upload_snapshot(unused);
        small->render(settings(256, 16, 4, true), out);  // nothing to refuse
    }
    if (old) setenv("SORA_MAX_GPU_MIB", saved.c_str(), 1);
    else unsetenv("SORA_MAX_GPU_MIB");
    metal = hal::make_metal_backend();
}

}  // namespace

// Every part, or only the one that is named, or with "other" all but the unbiased_* ones. They do not depend on each other.
int main(int argc, char** argv) {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    const std::string only = argc > 1 ? argv[1] : "";
    const std::pair<const char*, void (*)()> parts[] = {
        {"search", test_search},   {"tree", test_tree}, {"density", test_density},   {"nothing", test_nothing_to_do}, {"parity", test_parity},
        {"noise", test_noise},     {"unbiased_1", [] { test_unbiased(false); }}, {"unbiased_2", [] { test_unbiased(true); }}, {"way", test_what_is_on_the_way}, {"widths", test_widths}, {"memory", test_refusals_and_memory},
    };
    bool any = false;
    for (const auto& [name, run] : parts)
        if (only.empty() || only == name || (only == "other" && !std::string(name).starts_with("unbiased_"))) run(), any = true;
    CHECK(any);  // a name that no part has is a mistake
    return test::finish();
}
