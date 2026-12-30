// Textures, holes, glass, environment maps and fog: closed-form answers for both backends, the backends against each
// other, and the fast mode against the path tracer.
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

    Handle<Mesh> mesh(Mesh m) {
        const auto h = session.reserve_mesh();
        delta.set_mesh(h, std::move(m));
        return h;
    }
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
    void add(Mesh m, MaterialDesc material_, const Affine& at) {
        delta.set_instance(session.reserve_instance(), {mesh(std::move(m)), material(material_), still(at), true});
    }
    Snapshot commit() { return session.commit(std::exchange(delta, {})); }
};

TextureDesc constant_texture(Vec3 c, float alpha = 1.0f) { return {1, 1, {c.x, c.y, c.z, alpha}, {}}; }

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
    for (Vec3 c : out.linear) CHECK(c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f);
    return out;
}

Vec3 mean(const hal::RenderOutput& out) {
    double s[3] = {};
    for (Vec3 c : out.linear) {
        s[0] += c.x;
        s[1] += c.y;
        s[2] += c.z;
    }
    const auto n = static_cast<double>(out.linear.size());
    return vec3(static_cast<float>(s[0] / n), static_cast<float>(s[1] / n), static_cast<float>(s[2] / n));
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

void near(const std::string& label, double value, double expected, double tolerance) {
    std::printf("  %-44s %.6f, expected %.6f\n", label.c_str(), value, expected);
    CHECK(std::abs(value - expected) <= tolerance);
}

// The mean of every channel against a known value, on both backends.
void check_mean(const std::string& label, const Snapshot& snapshot, const hal::RenderConfig& config, Vec3 expected,
                double tolerance) {
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const Vec3 m = mean(render(*backend, snapshot, config));
        near(label + " " + backend->name() + " R", m.x, expected.x, tolerance);
        near(label + " " + backend->name() + " G", m.y, expected.y, tolerance);
        near(label + " " + backend->name() + " B", m.z, expected.z, tolerance);
    }
}

void check_parity(const std::string& label, const Snapshot& snapshot, const hal::RenderConfig& config,
                  double tolerance) {
    const double error = relative_l1(render(*metal, snapshot, config), render(*cpu, snapshot, config));
    std::printf("  parity %-37s relative L1 %.2e\n", label.c_str(), error);
    CHECK(error < tolerance);
}

// --- Shared arithmetic -----------------------------------------------------------------------

void test_texture_lookup() {
    std::printf("texture lookup\n");
    // A 3 x 2 image whose texels are numbered; row 0 is the upper one.
    const auto value = [](Vec2 uv, bool clamp) {
        const BilinearTap t = bilinear_tap(uv, 3, 2, clamp);
        const auto texel = [](std::uint32_t i) { return Texel{vec3(static_cast<float>(i)), 1.0f}; };
        CHECK(t.i00 < 6 && t.i10 < 6 && t.i01 < 6 && t.i11 < 6);
        return mix_texels(t, texel(t.i00), texel(t.i10), texel(t.i01), texel(t.i11)).color.x;
    };
    const auto centre = [](int x, int y) { return vec2((static_cast<float>(x) + 0.5f) / 3, 1 - (static_cast<float>(y) + 0.5f) / 2); };
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 3; ++x) {
            near("texel centre", value(centre(x, y), false), y * 3 + x, 1e-5);
            near("repeated", value(centre(x, y) + vec2(-4, 7), false), y * 3 + x, 2e-5);
        }
    near("between two columns", value(vec2(1.0f / 3, 0.75f), false), 0.5, 1e-5);
    near("between two rows", value(vec2(0.5f / 3, 0.5f), false), 1.5, 1e-5);
    near("across the right edge", value(vec2(0.0f, 0.75f), false), 1.0, 1e-5);
    near("upper edge, repeating", value(vec2(0.5f / 3, 1.0f), false), 1.5, 1e-5);
    near("upper edge, clamped", value(vec2(0.5f / 3, 1.0f), true), 0.0, 1e-5);
    near("lower edge, clamped", value(vec2(0.5f / 3, 0.0f), true), 3.0, 1e-5);
    for (float bad : {INFINITY, -INFINITY, NAN, 1e30f, -1e-30f}) (void)value(vec2(bad, bad), false);

    for (Vec3 d : {Vec3{1, 0, 0}, {0, 0, -1}, {-1, 2, 3}, {0.1f, -5, 0.2f}, {0, 0.3f, 1e-3f}}) {
        d = normalize(d);
        CHECK(length(equirect_direction(equirect_uv(d)) - d) < 1e-3f);
    }
    // Close to the poles, too, where the cosine has long been rounded to one: the third of 16384 rows is not the first.
    for (float pole : {1.0f, -1.0f})
        for (float angle : {1e-5f, 1e-4f, 2.5f * kPi / 16384, 1e-3f}) {
            const float v = equirect_uv({std::sin(angle), pole * std::cos(angle), 0}).y;
            CHECK(std::abs((pole > 0 ? 1.0f - v : v) * kPi - angle) < 5e-7f);
        }
    CHECK(equirect_uv({0, 1, 0}).y == 1.0f && std::abs(equirect_uv({0, -1, 0}).y) < 1e-6f);
    CHECK(equirect_uv({0, 0, -1}).x == 0.5f && std::abs(equirect_uv({1, 0, 0}).x - 0.75f) < 1e-6f);

    const auto decoded = texels({1, 1, {}, {0, 128, 255, 51}})[0];
    near("sRGB 128", decoded.color.y, 0.21586050, 1e-6);
    CHECK(decoded.color.x == 0.0f && decoded.color.z == 1.0f && decoded.alpha == 0.2f);
}

void test_refraction() {
    std::printf("refraction\n");
    near("reflectance at normal incidence", fresnel_refraction(1.0f, 1 / 1.5f).reflectance, 0.04, 1e-6);
    const float beyond_critical = std::cos(std::asin(1 / 1.5f) + 0.01f);
    CHECK(fresnel_refraction(beyond_critical, 1.5f).reflectance == 1.0f);
    // Both directions through a surface reflect the same share.
    for (float c : {0.9f, 0.5f, 0.1f}) {
        const Refraction in = fresnel_refraction(c, 1 / 1.33f);
        near("reversibility", fresnel_refraction(in.cos_t, 1.33f).reflectance, in.reflectance, 1e-5);
    }
    const Vec3 n{0, 1, 0};
    for (float eta : {1 / 1.5f, 1.2f}) {
        const Vec3 wo = normalize(vec3(0.6f, 0.8f, 0));
        const GlassSample t = sample_glass(n, wo, eta, 0.999f), r = sample_glass(n, wo, eta, 0.0f);
        CHECK(t.refracted && !r.refracted);
        near("Snell", -t.wi.x, 0.6 * eta, 1e-6);
        near("refracted rays have unit length", length(t.wi), 1, 1e-6);
        CHECK(length(r.wi - vec3(-0.6f, 0.8f, 0)) < 1e-6f);
    }
}

// Fog so far up that hardly anything is there, and so far down that its density has stopped growing: density, depth and the
// inverse of the depth describe the same fog, held against double precision.
void test_fog_extremes() {
    std::printf("fog far above and far below\n");
    struct Case {
        const char* name;
        float density, falloff, base, y, dy, end;
    };
    const Case cases[] = {
        {"down from where a float ends", 1e-6f, 1, 0, 59, -1, 1e30f},
        {"down from just as high, slanted", 1e-3f, 0.5f, 0, 119, -0.4f, 1e30f},
        {"down from far above", 1e-6f, 1, 0, 200, -1, 1e30f},
        {"up from far above", 1e3f, 1, 0, 65, 1, 1e30f},
        {"level, far above", 1e3f, 1, 0, 62, 0, 50},
        {"up, hardly thinner", 1e-9f, 1e-4f, 0, 1, 0.5f, 100},
        {"below", 1e-28f, 1, 66, 0, -1, 10},
        {"below, level", 1e-28f, 1, 66, 0, 0, 40},
        {"below, upwards", 1e-28f, 1, 66, -30, 1, 20},
        {"into it", 1e-27f, 0.5f, 130, 20, -1, 60},
        {"into it, without an end", 1e-28f, 1, 66, 8, -0.6f, 1e30f},
        {"out of it", 1e-27f, 0.5f, 130, -5, 0.8f, 200},
        {"out of it, without an end", 1e-28f, 1, 66, 0, 1, 1e30f},
    };
    for (const Case& c : cases) {
        Fog fog{};
        fog.density = c.density;
        fog.height_falloff = c.falloff;
        fog.base_height = c.base;
        const Vec3 o{0, c.y, 0}, d{std::sqrt(1 - c.dy * c.dy), c.dy, 0};
        const double rate = double{c.falloff} * double{c.dy}, start = double{c.falloff} * (double{c.base} - double{c.y});
        const auto density = [&](double t) { return double{c.density} * std::exp(std::min(start - rate * t, 60.0)); };
        // Of the part where it changes, from its denser end.
        const auto change = [&](double from, double to) {
            return rate == 0 ? density(from) * (to - from)
                             : std::max(density(from), density(to)) * -std::expm1(-std::abs(rate) * (to - from)) / std::abs(rate);
        };
        const auto depth = [&](double t) {
            const double bend = rate == 0 ? (start > 60 ? t : 0) : std::clamp((start - 60) / rate, 0.0, t);
            if (rate == 0) return density(0) * t;
            return rate > 0 ? density(0) * bend + change(bend, t) : change(0, bend) + density(t) * (t - bend);
        };
        const double end = double{c.end}, opacity = -std::expm1(-depth(end));
        const float found = fog_opacity(fog, o, d, c.end);
        near(std::string(c.name) + ": opacity", static_cast<double>(found) / opacity, 1, 1e-3);
        double apart = 0, wrong = 0, sum = 0, last = 0, last_pdf = static_cast<double>(fog_stop_pdf(fog, o, d, 0.0f, found));
        constexpr int kSteps = 4000;
        int missing = 0;
        for (int i = 0; i < kSteps; ++i) {
            const float u = (static_cast<float>(i) + 0.5f) / kSteps;
            const DistanceSample s = sample_fog_transmittance(fog, o, d, c.end, found, u);
            if (!(s.pdf > 0.0f && std::isfinite(s.pdf))) {
                ++missing;
                continue;
            }
            const double t = static_cast<double>(s.distance), pdf = static_cast<double>(s.pdf);
            apart = std::max(apart, std::abs(-std::expm1(-depth(t)) / opacity - double{u}));
            wrong = std::max(wrong, std::abs(pdf * opacity / (density(t) * std::exp(-depth(t))) - 1));
            sum += 0.5 * (pdf + last_pdf) * (t - last);
            last = t;
            last_pdf = pdf;
        }
        CHECK(missing == 0);
        near(std::string(c.name) + ": share before the sample", apart, 0, 1e-3);
        near(std::string(c.name) + ": density of the samples", wrong, 0, 1e-3);
        // From nothing on, which takes long far above, up to the last sample: all but half a step.
        near(std::string(c.name) + ": integral of the density", sum, 1 - 0.5 / kSteps, 2e-2);
    }
}

// Points in the fog by the closed-form inverse of what it stops, for any direction, height and length, u = 1 included,
// which rounding on a GPU may lead to.
void test_fog_distances() {
    std::printf("distances in fog\n");
    double worst = 0;
    for (float density : {1e-4f, 0.04f, 3.0f})
        for (float falloff : {0.0f, 1e-4f, 0.12f, 5.0f})
            for (float dy : {-1.0f, -0.3f, -1e-4f, 0.0f, 1e-4f, 0.3f, 1.0f})
                for (float y : {-1.0f, 0.5f, 20.0f, 1000.0f})
                    for (float end : {0.01f, 7.0f, 900.0f, 3.7e29f, 1e30f}) {
                        Fog fog{};
                        fog.density = density;
                        fog.height_falloff = falloff;
                        fog.base_height = 0.2f;
                        fog.anisotropy_g = 0.5f;
                        const Vec3 o{0, y, 0}, d{std::sqrt(1 - dy * dy), dy, 0};
                        const float opacity = fog_opacity(fog, o, d, end);
                        CHECK(opacity >= 0.0f && opacity <= 1.0f);
                        const FogPassage passage = fog_passage(fog, o, d, end);
                        CHECK(passage.opacity == opacity && passage.transmittance == fog_transmittance(fog, o, d, end));
                        const float all = fog_depth(fog, o, d, end);
                        CHECK(all >= 0.0f && std::isfinite(all));
                        for (float u : {0.0f, 1e-6f, 0.25f, 0.5f, 0.75f, 0.99999994f, 1.0f}) {
                            const DistanceSample s = sample_fog_transmittance(fog, o, d, end, opacity, u);
                            CHECK(s.distance >= 0.0f && s.distance <= end);
                            CHECK(s.pdf >= 0.0f && std::isfinite(s.pdf));
                            const DistanceSample both = sample_fog_distance(fog, o, d, end, opacity, {2, 1, 0.5f}, u);
                            CHECK(both.pdf >= 0.0f && std::isfinite(both.pdf));
                            // The same with everything that is known of the way back.
                            const FogPoint point = sample_fog_point(fog, o, d, end, opacity, {2, 1, 0.5f}, u);
                            CHECK((point.pdf > 0.0f) == (both.pdf > 0.0f) && point.distance == both.distance);
                            CHECK(std::abs(point.pdf - both.pdf) <= 1e-4f * both.pdf);
                            CHECK(point.reached == fog_density(fog, o.y + d.y * point.distance) *
                                                       fog_transmittance(fog, o, d, point.distance));
                            // As much of the light has been stopped there as u says. Where a float cannot tell heights
                            // apart well enough, the depth cannot be, either.
                            if (s.pdf > 0.0f && opacity > 1e-20f && u < 0.9f && y < 100.0f && !(dy < 0.0f && end > 1e3f)) {
                                const double part = fog_opacity(fog, o, d, s.distance) / opacity;
                                worst = std::max(worst, std::abs(part - double{u}));
                            }
                        }
                    }
    near("share of the light stopped before the sample", worst, 0, 2e-3);

    // The density belongs to the samples: the mean of 1 / pdf is the length, whatever the technique.
    Fog fog{};
    fog.density = 0.3f;
    fog.height_falloff = 0.7f;
    const Vec3 o{0, 1, 0}, d{0.6f, 0.8f, 0}, lamp{1, 1.5f, 0.4f};
    const float opacity = fog_opacity(fog, o, d, 3.0f);
    double one = 0, both = 0;
    constexpr int kCount = 100000;
    for (int i = 0; i < kCount; ++i) {
        const auto u = static_cast<float>((i + 0.5) / kCount);
        one += 1.0 / sample_fog_transmittance(fog, o, d, 3, opacity, u).pdf / kCount;
        both += 1.0 / sample_fog_distance(fog, o, d, 3, opacity, lamp, u).pdf / kCount;
        const DistanceSample s = sample_equiangular(o, d, 3, lamp, u);
        CHECK(std::abs(equiangular_pdf(o, d, 3, lamp, s.distance) / s.pdf - 1.0f) < 1e-4f);
    }
    near("length from distances by transmittance", one, 3, 1e-3);
    near("length from distances by both techniques", both, 3, 1e-3);
    // From so high that the density there is below the smallest float: samples lie where the fog is.
    fog.height_falloff = 0.5f;
    const float high = fog_opacity(fog, {0, 1000, 0}, {0, -1, 0}, 1000.0f);
    const DistanceSample ground = sample_fog_transmittance(fog, {0, 1000, 0}, {0, -1, 0}, 1000.0f, high, 0.5f);
    near("half of the light from far above", fog_opacity(fog, {0, 1000, 0}, {0, -1, 0}, ground.distance) / high, 0.5, 1e-3);
}

void test_fog_arithmetic() {
    std::printf("fog arithmetic\n");
    Fog fog{};
    fog.density = 0.3f;
    fog.base_height = 0.5f;
    for (float falloff : {0.0f, 0.001f, 0.7f, 5.0f}) {
        fog.height_falloff = falloff;
        for (float dy : {-0.8f, -1e-4f, 0.0f, 0.3f, 1.0f}) {
            const Vec3 o{0, 1.2f, 0}, d{std::sqrt(1 - dy * dy), dy, 0};
            double depth = 0;
            constexpr int kSteps = 20000;
            for (int i = 0; i < kSteps; ++i)
                depth += 0.3 * std::exp(-double{falloff} * (1.2 + double{dy} * 2.5 * (i + 0.5) / kSteps - 0.5)) * 2.5 / kSteps;
            CHECK(std::abs(fog_transmittance(fog, o, d, 2.5f) - std::exp(-depth)) < 1e-5);
            // Rays without an end, starting anywhere.
            for (float y : {-1e4f, 0.0f, 1e4f}) {
                const float t = fog_transmittance(fog, {0, y, 0}, d, 1e30f);
                CHECK(t >= 0.0f && t <= 1.0f);
            }
        }
    }
    fog.height_falloff = 0.5f;
    near("straight up to infinity", fog_transmittance(fog, {0, 0.5f, 0}, {0, 1, 0}, 1e30f), std::exp(-0.6), 1e-6);

    // Endless rays that leave the fog fast, and rays that come down from far above it. Every one has a closed form.
    const auto exact = [&](double y, double dy, double length) {
        const double rate = double{fog.height_falloff} * dy;
        const double here = double{fog.density} * std::exp(-double{fog.height_falloff} * (y - double{fog.base_height}));
        const double there = double{fog.density} * std::exp(-double{fog.height_falloff} * (y + dy * length - double{fog.base_height}));
        return std::exp(-(here - there) / rate);
    };
    fog.density = 1.0f;
    fog.base_height = 0.0f;
    for (float falloff : {0.5f, 4.0f, 10.0f}) {
        fog.height_falloff = falloff;
        for (float dy : {0.01f, 0.25f, 1.0f}) {
            const Vec3 d{std::sqrt(1 - dy * dy), dy, 0};
            near("upwards without an end", fog_transmittance(fog, {0, 0.3f, 0}, d, 1e30f), exact(0.3, dy, 1e30), 1e-5);
        }
        near("downwards without an end", fog_transmittance(fog, {0, 3, 0}, {0, -1, 0}, 1e30f), 0, 0);
    }
    fog.density = 0.03f;
    fog.height_falloff = 0.5f;
    for (float y : {30.0f, 119.0f, 121.0f, 1000.0f})
        for (float end : {0.0f, 2.0f, 0.5f * y})
            near("down from " + std::to_string(y).substr(0, 6) + " to " + std::to_string(end).substr(0, 5),
                 fog_transmittance(fog, {0, y, 0}, {0, -1, 0}, y - end), exact(y, -1, y - end), 2e-5);
    near("level, far above", fog_transmittance(fog, {0, 1000, 0}, {1, 0, 0}, 1e30f), 1, 0);
    near("level, far below", fog_transmittance(fog, {0, -1000, 0}, {1, 0, 0}, 1.0f), 0, 0);
    for (float g : {-0.5f, 0.0f, 0.85f}) {
        double sum = 0;
        constexpr int kSteps = 100000;
        for (int i = 0; i < kSteps; ++i) sum += phase_hg(g, static_cast<float>(-1 + 2 * (i + 0.5) / kSteps));
        near("phase function integrates to one", sum * 2 / kSteps * 2 * kPiD, 1, 1e-3);
    }
    double length_ = 0;
    constexpr int kSteps = 100000;
    for (int i = 0; i < kSteps; ++i) {
        const DistanceSample s = sample_equiangular({0, 0, 0}, {1, 0, 0}, 4, {1, 0.5f, 0}, static_cast<float>((i + 0.5) / kSteps));
        CHECK(s.distance >= 0.0f && s.distance <= 4.0f && s.pdf > 0.0f);
        length_ += 1.0 / s.pdf / kSteps;
    }
    near("equiangular density", length_, 4, 1e-3);
    // At the end of a ray that never hits anything, no sample may jump to the start, where its weight would be
    // enormous. One stands for the largest uniforms, which a GPU that fuses multiplications and additions rounds to it.
    for (float d : {0.0f, 0.5f, 3.0f}) {
        const DistanceSample s = sample_equiangular({0, 0, 0}, {1, 0, 0}, 1e30f, {1, d, 0}, 1.0f);
        CHECK(s.pdf == 0.0f || s.distance > 1.0f);
    }
}

// --- Textures and holes ----------------------------------------------------------------------

Mesh textured_quad() {  // of make_quad(), with u along +x and v along -z
    Mesh m = make_quad();
    m.uvs = {{0, 1}, {0, 0}, {1, 0}, {1, 1}};
    return m;
}
const Affine kFacingZ = rotation_x(kPi / 2);  // turns make_quad() towards +z, with -z becoming +y

void test_texture_render() {
    std::printf("textures\n");
    // Four texels, seen face to face. The pixels at their centres show their exact colours.
    Stage s;
    auto m = make_emitter(vec3(2.0f));
    m.emission_tex = s.texture({2, 2, {1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0.5f, 0.5f, 0.5f, 1}, {}});
    s.add(textured_quad(), m, kFacingZ);
    s.delta.set_camera({{0, 0, 1}, {0, 0, 0}, {0, 1, 0}, 2 * 180 / kPi * std::atan(0.5f)});
    const Snapshot snapshot = s.commit();
    const auto config = settings(64, 64, 16, 0);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, snapshot, config);
        const auto at = [&](int x, int y) {  // mean of the four pixels around a texel centre
            const auto p = [&](int i, int j) { return out.linear[static_cast<std::size_t>((y + j) * 64 + x + i)]; };
            return (p(-1, -1) + p(0, -1) + p(-1, 0) + p(0, 0)) * 0.25f;
        };
        // Interpolation takes 1/32 of the difference to the neighbour per pixel of distance.
        CHECK(length(at(16, 16) - vec3(2, 0, 0)) < 0.1f);
        CHECK(length(at(48, 16) - vec3(0, 2, 0)) < 0.1f);
        CHECK(length(at(16, 48) - vec3(0, 0, 2)) < 0.1f);
        CHECK(length(at(48, 48) - vec3(1, 1, 1)) < 0.1f);
    }
    check_parity("emission texture", snapshot, config, 1e-5);

    // Albedo and roughness from textures that are uniform give the image of the plain numbers.
    const auto sphere = [](bool textured) {
        Stage t;
        auto ball = make_material(textured ? vec3(1.0f) : vec3(0.8f, 0.4f, 0.2f), textured ? 1.0f : 0.25f, 0.3f);
        if (textured) {
            ball.base_color_tex = t.texture(constant_texture({0.8f, 0.4f, 0.2f}));
            ball.roughness_tex = t.texture(constant_texture({0, 0.25f, 0}));
        }
        t.add(make_sphere(3), ball, identity());
        t.add(make_quad(), make_emitter(vec3(5.0f)), translation({0, 3, 0}) * rotation_x(kPi));
        t.delta.set_environment(vec3(0.2f));
        return t.commit();
    };
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const double error = relative_l1(render(*backend, sphere(true), settings(48, 48, 8, 4)),
                                         render(*backend, sphere(false), settings(48, 48, 8, 4)));
        CHECK(error < 1e-5);
    }
}

// The inside of a box that emits 0.5 and reflects 0.5, in an environment of one. With holes in it or without, every ray
// sees one, provided that light samples, their weights and the rays that hit a wall agree on what is there.
void test_enclosure() {
    std::printf("enclosure\n");
    Mesh box = make_box();
    for (std::size_t i = 0; i < box.indices.size(); i += 3) std::swap(box.indices[i + 1], box.indices[i + 2]);
    for (Vec3 p : box.positions) box.uvs.push_back({p.x, p.y + p.z});
    for (float alpha : {1.0f, 0.6f}) {
        Stage s;
        auto m = make_material(vec3(1.0f), 1.0f, 0.0f, 0.0f);
        m.emission = vec3(1.0f);
        m.opacity = alpha;
        m.base_color_tex = m.emission_tex = s.texture(constant_texture(vec3(0.5f)));
        s.add(box, m, scaling({2, 1, 3}));
        s.delta.set_environment(vec3(1.0f));
        s.delta.set_camera({{0.3f, 0.2f, 0.7f}, {-0.4f, -0.3f, -1.0f}, {0, 1, 0}, 70.0f});
        check_mean(alpha < 1 ? "walls with holes" : "textured walls", s.commit(), settings(64, 64, 64, 24), vec3(1.0f),
                   0.005);
    }
}

void test_cutouts() {
    std::printf("cutouts\n");
    const auto screen = [](MaterialDesc m, std::optional<TextureDesc> texture) {
        Stage s;
        if (texture) m.base_color_tex = s.texture(*texture);
        s.add(textured_quad(), m, kFacingZ);
        s.delta.set_environment(vec3(1.0f));
        s.delta.set_camera({{0, 0, 1}, {0, 0, 0}, {0, 1, 0}, 2 * 180 / kPi * std::atan(0.5f)});
        return s.commit();
    };
    auto black = make_material(vec3(0.0f), 1, 0, 0);
    black.opacity = 0.3f;
    check_mean("opacity", screen(black, {}), settings(64, 64, 64, 2), vec3(0.7f), 0.005);

    // Alpha 0 on the left and 1 on the right: with a cutoff at one half the edges are in the middle and, because the
    // image repeats, at the sides.
    const TextureDesc half{2, 1, {1, 1, 1, 0, 1, 1, 1, 1}, {}};
    black.opacity = 1.0f;
    black.alpha_cutoff = 0.5f;
    const Snapshot leaf = screen(black, half);
    CHECK(features(*leaf.state) == (kFeatureTextures | kFeatureCutouts));
    check_mean("cutoff", leaf, settings(64, 64, 16, 2), vec3(0.5f), 0.01);
    check_parity("cutoff", leaf, settings(64, 64, 16, 2), 1e-3);
    black.alpha_cutoff = 0.0f;
    CHECK(features(*screen(black, half).state) == (kFeatureTextures | kFeatureCutouts));  // the alpha alone does it
    check_mean("alpha", screen(black, half), settings(64, 64, 64, 2), vec3(0.5f), 0.005);

    // Half of the light passes a screen that is half there, by light samples as well as by scattered rays.
    const auto lit_floor = [](float opacity) {
        Stage s;
        s.add(make_quad(), make_material(vec3(0.8f), 1, 0, 0), scaling({4, 1, 4}));
        s.add(make_quad(), make_emitter(vec3(10.0f)), translation({0, 2, 0}) * rotation_x(kPi));
        auto m = make_material(vec3(0.0f), 1, 0, 0);
        m.opacity = opacity;
        s.add(make_quad(), m, translation({0, 1, 0}) * scaling({4, 1, 4}));
        s.delta.set_camera({{0, 0.8f, 1.5f}, {0, 0, 0}, {0, 1, 0}, 40.0f});
        return s.commit();
    };
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto config = settings(64, 64, 256, 1);
        const double open = mean(render(*backend, lit_floor(0.0f), config)).x;
        near("light through a screen", mean(render(*backend, lit_floor(0.5f), config)).x / open, 0.5, 0.01);
    }
}

// --- Glass -----------------------------------------------------------------------------------

void test_glass() {
    std::printf("glass\n");
    const auto furnace = [](MaterialDesc m) {
        Stage s;
        s.add(make_sphere(4), m, identity());
        s.delta.set_environment(vec3(1.0f));
        s.delta.set_camera({{0, 0, 4}, {0, 0, 0}, {0, 1, 0}, 40.0f});
        return s.commit();
    };
    check_mean("glass furnace", furnace(make_glass()), settings(64, 64, 64, 48), vec3(1.0f), 0.002);
    check_parity("glass furnace", furnace(make_glass()), settings(64, 64, 16, 48), 0.01);
    auto mixed = make_material(vec3(1.0f), 1.0f, 0.0f, 0.0f);
    mixed.transmission = 0.5f;
    check_mean("half glass, half white furnace", furnace(mixed), settings(64, 64, 64, 64), vec3(1.0f), 0.005);

    // A white floor under water.
    Stage pool;
    pool.add(make_quad(), make_material(vec3(1.0f), 1, 0, 0), scaling({20, 1, 20}));
    pool.add(make_box(), make_glass(1.33f), translation({0, 0.501f, 0}) * scaling({20, 1, 20}));
    pool.delta.set_environment(vec3(1.0f));
    pool.delta.set_camera({{0, 3, 3}, {0, 0, 0}, {0, 1, 0}, 40.0f});
    check_mean("water furnace", pool.commit(), settings(32, 32, 256, 64), vec3(1.0f), 0.01);

    // A pane between the camera and a bright wall: all orders of internal reflection, with absorption.
    Stage pane;
    const Vec3 absorption{0.0f, 1.0f, 4.0f};
    pane.add(make_box(), make_glass(1.5f, absorption), scaling({4, 4, 0.5f}));
    pane.add(make_quad(), make_emitter(vec3(1.0f)), translation({0, 0, -2}) * kFacingZ * scaling({9, 1, 9}));
    pane.delta.set_camera({{0, 0, 3}, {0, 0, 0}, {0, 1, 0}, 1.0f});
    const auto through = [](double a) {
        const double r = 0.04, t = std::exp(-a * 0.5);
        return static_cast<float>((1 - r) * (1 - r) * t / (1 - r * r * t * t));
    };
    check_mean("pane", pane.commit(), settings(64, 64, 256, 16), {through(0), through(1), through(4)}, 0.003);

    // A ball lens swaps left and right.
    Stage lens;
    auto card = make_emitter(vec3(1.0f));
    card.emission_tex = lens.texture({2, 1, {1, 0, 0, 1, 0, 1, 0, 1}, {}});
    lens.add(textured_quad(), card, translation({0, 0, -3}) * kFacingZ * scaling({0.7f, 1, 0.7f}));
    lens.add(make_sphere(5), make_glass(), identity());
    lens.delta.set_camera({{0, 0, 6}, {0, 0, 0}, {0, 1, 0}, 12.0f});
    const Snapshot ball = lens.commit();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, ball, settings(32, 32, 32, 8));
        const Vec3 left = out.linear[16 * 32 + 8], right = out.linear[16 * 32 + 24];
        CHECK(left.y > 2 * left.x && right.x > 2 * right.y);
    }
    check_parity("ball lens", ball, settings(64, 64, 16, 8), 0.01);
}

// --- Environment maps ------------------------------------------------------------------------

void test_environment() {
    std::printf("environment maps\n");
    // Without anything in view, a pixel is the map in its direction. The colours of this one are the directions.
    TextureDesc map{128, 64, {}, {}};
    for (int row = 0; row < 64; ++row)
        for (int column = 0; column < 128; ++column) {
            const double theta = kPiD * (row + 0.5) / 64, phi = 2 * kPiD * ((column + 0.5) / 128 - 0.5);
            for (double v : {std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi), 1.0})
                map.linear.push_back(static_cast<float>(0.5 + 0.5 * v));
        }
    Stage s;
    s.add(make_quad(), make_material(vec3(0.5f)), translation({0, 0, 50}));  // behind the camera
    const Camera camera{{0, 0, 5}, {1, 0.5f, 2}, {0, 1, 0}, 60.0f};
    s.delta.set_camera(camera).set_environment_map(map).set_environment({0.25f, 0, 0});
    const Snapshot sky = s.commit();
    CHECK(features(*sky.state) == kFeatureEnvironmentMap);
    const auto config = settings(64, 64, 16, 0);
    const CameraBasis basis = camera_basis(camera, 64, 64);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto out = render(*backend, sky, config);
        double worst = 0;
        for (std::uint32_t y = 0; y < 64; ++y)
            for (std::uint32_t x = 0; x < 64; ++x) {
                const Vec3 d = camera_direction(basis, static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, 64, 64);
                const Vec3 c = out.linear[y * 64 + x] - vec3(0.25f, 0, 0);
                worst = std::max<double>(worst, length(c - (d * 0.5f + vec3(0.5f))));
            }
        std::printf("  %s: largest error %.4f\n", backend->name(), worst);
        CHECK(worst < 0.005);
    }
    check_parity("sky", sky, config, 1e-5);

    Stage furnace;
    furnace.add(make_sphere(4), make_material(vec3(1.0f), 1, 0, 0), identity());
    furnace.delta.set_environment_map(constant_texture(vec3(1.0f)));
    const Snapshot lit = furnace.commit();
    check_mean("map furnace", lit, settings(64, 64, 32, 8), vec3(1.0f), 0.002);
    // Changing the map alone reaches the backends, and so does taking it away.
    check_mean("map replaced", furnace.session.commit(SceneDelta().set_environment_map(constant_texture(vec3(0.5f)))),
               settings(64, 64, 32, 8), vec3(0.5f), 0.002);
    check_mean("map removed", furnace.session.commit(SceneDelta().remove_environment_map()), settings(64, 64, 4, 8),
               vec3(0.0f), 0.0);

    const auto overcast = make_sky({.zenith = vec3(3.0f), .overcast = 1.0f}, 8, 256);
    near("overcast zenith", overcast.linear[0], 3, 0.01);
    near("overcast horizon", overcast.linear[127 * 8 * 4], 1, 0.02);
}

// --- Fog -------------------------------------------------------------------------------------

void test_fog() {
    std::printf("fog\n");
    // A white ball in fog that scatters everything, with the same light from everywhere.
    Stage s;
    s.add(make_sphere(4), make_material(vec3(1.0f), 1, 0, 0), identity());
    FogDesc fog{};
    fog.density = 0.3f;
    fog.height_falloff = 0.4f;
    fog.scatter_albedo = vec3(1.0f);
    fog.inscatter_radiance = vec3(1.0f);
    s.delta.set_environment(vec3(1.0f)).set_fog(fog);
    check_mean("fog furnace", s.commit(), settings(64, 64, 32, 16), vec3(1.0f), 0.002);

    // Fog that only absorbs, in front of a wall.
    Stage wall;
    wall.add(make_quad(), make_emitter(vec3(1.0f)), kFacingZ * scaling({9, 1, 9}));
    wall.delta.set_camera({{0, 0, 4}, {0, 0, 0}, {0, 1, 0}, 1.0f});
    fog = {};
    fog.density = 0.25f;
    wall.delta.set_fog(fog);
    check_mean("absorbing fog", wall.commit(), settings(32, 32, 4, 4), vec3(std::exp(-1.0f)), 1e-4);

    // A lamp beside the line of sight, against a quadrature of the single scattering integral.
    Stage lamp;
    constexpr double kSide = 0.05, kRadiance = 400, kHeight = 1.5;
    lamp.add(make_quad(), make_emitter(vec3(static_cast<float>(kRadiance))),
             translation({0, static_cast<float>(kHeight), 0}) * rotation_x(kPi) * scaling({kSide, 1, kSide}));
    lamp.add(make_quad(), make_material(vec3(0.0f), 1, 0, 0), translation({0, 0, -3}) * kFacingZ * scaling({9, 1, 9}));
    lamp.delta.set_camera({{0, 0, 3}, {0, 0, 0}, {0, 1, 0}, 0.5f});
    fog.density = 0.2f;
    fog.height_falloff = 0.5f;
    fog.base_height = 0.2f;
    fog.anisotropy_g = 0.6f;
    fog.scatter_albedo = {0.9f, 0.5f, 0.0f};
    lamp.delta.set_fog(fog);
    double expected = 0;
    constexpr int kSteps = 4000;
    const auto density = [](double y) { return 0.2 * std::exp(-0.5 * (y - 0.2)); };
    for (int i = 0; i < kSteps; ++i) {
        const double z = 3 - 6 * (i + 0.5) / kSteps, d2 = kHeight * kHeight + z * z, d = std::sqrt(d2);
        const double cos_light = kHeight / d, cosine = z / d;  // travelling along -z, the lamp is at z = 0
        const double depth_light = (density(0) - density(kHeight)) / (0.5 * kHeight) * d;
        const double phase = (1 - 0.36) / (4 * kPiD * std::pow(1.36 - 1.2 * cosine, 1.5));
        expected += density(0) * std::exp(-density(0) * (3 - z) - depth_light) * phase * kRadiance * kSide * kSide *
                    cos_light / d2 * 6 / kSteps;
    }
    const Snapshot glow = lamp.commit();
    check_mean("glow of a lamp", glow, settings(32, 32, 256, 1),
               {static_cast<float>(0.9 * expected), static_cast<float>(0.5 * expected), 0.0f}, 0.01 * expected);
    check_parity("glow of a lamp", glow, settings(32, 32, 16, 1), 1e-3);

    // The same lamp with nothing behind it: the ray from the camera has no end.
    Stage open;
    open.add(make_quad(), make_emitter(vec3(static_cast<float>(kRadiance))),
             translation({0, static_cast<float>(kHeight), 0}) * rotation_x(kPi) * scaling({kSide, 1, kSide}));
    open.delta.set_camera({{0, 0, 3}, {0, 0, 0}, {0, 1, 0}, 0.5f}).set_fog(fog);
    double endless = 0;
    for (int i = 0; i < 100000; ++i) {
        const double z = 3 - 100 * (i + 0.5) / 100000, d2 = kHeight * kHeight + z * z, d = std::sqrt(d2);
        const double depth_light = (density(0) - density(kHeight)) / (0.5 * kHeight) * d;
        endless += density(0) * std::exp(-density(0) * (3 - z) - depth_light) * (1 - 0.36) /
                   (4 * kPiD * std::pow(1.36 - 1.2 * z / d, 1.5)) * kRadiance * kSide * kSide * kHeight / d / d2 / 1000;
    }
    check_mean("glow under an open sky", open.commit(), settings(32, 32, 1024, 1),
               {static_cast<float>(0.9 * endless), static_cast<float>(0.5 * endless), 0.0f}, 0.01 * endless);

    // The sky straight up, through fog that thins out within a tenth of a unit, and from far above fog on the ground.
    Stage sky;
    sky.add(make_quad(), make_emitter(vec3(1.0f)), scaling({20, 1, 20}));
    FogDesc thin{};
    thin.density = 1.0f;
    thin.height_falloff = 10.0f;
    sky.delta.set_environment(vec3(1.0f)).set_fog(thin).set_camera({{0, 0.0f, 50}, {0, 1, 50}, {0, 0, 1}, 1.0f});
    check_mean("sky above thin fog", sky.commit(), settings(16, 16, 4, 1), vec3(std::exp(-0.1f)), 1e-4);
    thin.density = 0.03f;
    thin.height_falloff = 0.5f;
    sky.delta.set_fog(thin).set_camera({{0, 1000, 0}, {0, 0, 0}, {0, 0, 1}, 0.5f});
    check_mean("ground seen from high above", sky.commit(), settings(16, 16, 4, 1), vec3(std::exp(-0.06f)), 1e-4);

    // No density, no fog: the same bits, whatever the other parameters say.
    const Snapshot plain = make_builtin_scene("cornell").session.current();
    auto program = make_builtin_scene("cornell");
    fog.density = 0.0f;
    fog.inscatter_radiance = vec3(5.0f);
    const Snapshot clear = program.session.commit(SceneDelta().set_fog(fog));
    CHECK(features(*plain.state) == 0 && features(*clear.state) == 0);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto a = render(*backend, plain, settings(80, 45, 8, 8)), b = render(*backend, clear, settings(80, 45, 8, 8));
        CHECK(std::memcmp(a.linear.data(), b.linear.data(), a.linear.size() * sizeof(Vec3)) == 0);
        CHECK(a.stats.shadow_rays == b.stats.shadow_rays && a.stats.path_rays == b.stats.path_rays);
    }
}

// --- Everything at once ----------------------------------------------------------------------

Snapshot everything(bool moving) {
    Stage s;
    auto floor = make_material(vec3(1.0f), 1.0f);
    floor.base_color_tex = s.texture({2, 2, {}, {200, 180, 90, 255, 40, 60, 90, 255, 40, 60, 90, 255, 200, 180, 90, 255}});
    floor.roughness_tex = s.texture({2, 1, {0, 0.1f, 0, 1, 0, 0.9f, 0, 1}, {}});
    Mesh tiled = textured_quad();
    for (Vec2& uv : tiled.uvs) uv = uv * 5;
    s.add(tiled, floor, scaling({8, 1, 8}));
    s.add(make_sphere(4), make_glass(1.5f, {0.1f, 0.5f, 1.0f}), translation({-0.8f, 0.7f, 0}) * scaling(vec3(0.7f)));
    auto leaf = make_material({0.3f, 0.8f, 0.2f}, 0.6f);
    leaf.alpha_cutoff = 0.5f;
    leaf.base_color_tex = s.texture({2, 2, {1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1}, {}});
    const auto mesh = s.mesh(textured_quad());
    const auto material = s.material(leaf);
    const Affine at = translation({0.9f, 0.8f, 0.2f}) * kFacingZ * scaling(vec3(1.2f));
    s.delta.set_instance(s.session.reserve_instance(),
                         {mesh, material, {at, moving ? translation({0.3f, 0.1f, 0}) * at : at}, true});
    s.add(make_quad(), make_emitter({20, 16, 10}), translation({0, 3, 0.5f}) * rotation_x(kPi) * scaling(vec3(0.6f)));
    FogDesc fog{};
    fog.density = 0.08f;
    fog.height_falloff = 0.3f;
    fog.scatter_albedo = vec3(0.9f);
    fog.inscatter_radiance = {0.02f, 0.03f, 0.05f};
    fog.anisotropy_g = 0.5f;
    s.delta.set_fog(fog).set_environment_map(make_sky({}, 64, 32));
    s.delta.set_camera({{0, 1.6f, 5}, {0, 0.7f, 0}, {0, 1, 0}, 40.0f});
    return s.commit();
}

void test_everything() {
    std::printf("everything at once\n");
    for (bool moving : {false, true}) {
        const Snapshot snapshot = everything(moving);
        CHECK(features(*snapshot.state) == 31u);
        const auto config = settings(80, 45, 32, 8);
        check_parity(moving ? "moving" : "still", snapshot, config, 0.01);
        for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
            auto split = config;
            split.max_wave_rays = 10000;
            CHECK(relative_l1(render(*backend, snapshot, split), render(*backend, snapshot, config)) < 1e-5);
        }
        auto profiled = config;
        profiled.profile = true;
        CHECK(relative_l1(render(*metal, snapshot, profiled), render(*metal, snapshot, config)) == 0.0);
    }
}

// --- The fast mode ---------------------------------------------------------------------------

constexpr std::uint32_t kFastWidth = 192, kFastHeight = 108;

// The mean of several images in the fast mode: with the filter each is the last frame of a sequence of its own.
hal::RenderOutput render_fast(const Snapshot& snapshot, bool denoise, int images) {
    auto config = settings(kFastWidth, kFastHeight, denoise ? 1 : 8, 8);
    config.mode = hal::RenderMode::kFast;
    config.denoise = denoise;
    metal->upload_snapshot(snapshot);
    hal::RenderOutput sum, out;
    sum.linear.assign(std::size_t{kFastWidth} * kFastHeight, vec3(0.0f));
    for (int image = 0; image < images; ++image) {
        for (int frame = 0; frame < (denoise ? 8 : 1); ++frame) {
            config.seed = static_cast<std::uint32_t>(1000 * (image + 1) + frame);
            config.continues = frame > 0;
            metal->render(config, out);
            CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
            for (Vec3 c : out.linear) CHECK(c.x >= 0 && c.y >= 0 && c.z >= 0 && std::isfinite(c.x + c.y + c.z));
        }
        for (std::size_t i = 0; i < sum.linear.size(); ++i)
            sum.linear[i] = sum.linear[i] + out.linear[i] * (1.0f / static_cast<float>(images));
    }
    sum.stats.mean_luminance = hal::mean_luminance(sum.linear);
    return sum;
}

float brightest(const hal::RenderOutput& out) {
    float most = 0;
    for (Vec3 c : out.linear) most = std::max(most, max_component(c));
    return most;
}

// A floor, a ball and a lamp, to which each scene adds one thing.
void add_room(Stage& s, MaterialDesc floor) {
    Mesh tiled = textured_quad();
    for (Vec2& uv : tiled.uvs) uv = uv * 4;
    s.add(tiled, floor, scaling({8, 1, 8}));
    s.add(make_sphere(4), make_material({0.7f, 0.3f, 0.2f}, 0.3f), translation({1.0f, 0.6f, -0.5f}) * scaling(vec3(0.6f)));
    s.add(make_quad(), make_emitter({20, 16, 10}), translation({0, 3, 0.5f}) * rotation_x(kPi) * scaling(vec3(0.6f)));
    s.delta.set_camera({{0, 1.6f, 5}, {0, 0.7f, 0}, {0, 1, 0}, 40.0f});
}
const MaterialDesc kPlainFloor = make_material(vec3(0.5f), 0.6f);

Snapshot fast_scene(const std::string& what) {
    Stage s;
    auto floor = kPlainFloor;
    if (what == "textures" || what.starts_with("wet textures")) {
        floor = make_material(vec3(1.0f), 1.0f);
        floor.base_color_tex = s.texture({2, 2, {}, {200, 180, 90, 255, 40, 60, 90, 255, 40, 60, 90, 255, 200, 180, 90, 255}});
        floor.roughness_tex = s.texture({2, 1, {0, 0.1f, 0, 1, 0, 0.9f, 0, 1}, {}});
        if (what != "textures") floor.clearcoat = 1, floor.clearcoat_roughness = what == "wet textures" ? 0.15f : what == "wet textures, dull" ? 0.49f : 1.0f;
    }
    add_room(s, floor);
    // Light that is focused by glass comes in rare bright paths. Other light keeps them from deciding the comparison.
    if (what.find("glass") != std::string::npos) s.delta.set_environment(vec3(0.3f));
    auto card = make_material({0.3f, 0.8f, 0.2f}, 0.6f);
    const Affine upright = translation({-0.8f, 0.8f, 0.2f}) * kFacingZ * scaling(vec3(1.2f));
    if (what == "glowing texture") {
        card = make_emitter(vec3(4.0f));
        card.emission_tex = s.texture({2, 2, {1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1}, {}});
        s.add(textured_quad(), card, upright);
    } else if (what == "leaf") {
        card.alpha_cutoff = 0.5f;
        card.base_color_tex = s.texture({2, 2, {1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1}, {}});
        s.add(textured_quad(), card, upright);
    } else if (what == "veiled card") {
        card.opacity = 0.4f;
        s.add(textured_quad(), card, upright);
    } else if (what == "sky") {
        s.delta.set_environment_map(make_sky({}, 64, 32)).set_environment({0.1f, 0, 0});
    } else if (what == "fog") {
        FogDesc fog{};
        fog.density = 0.15f;
        fog.height_falloff = 0.3f;
        fog.scatter_albedo = vec3(0.9f);
        fog.inscatter_radiance = {0.02f, 0.03f, 0.05f};
        fog.anisotropy_g = 0.5f;
        s.delta.set_fog(fog);
    } else if (what == "glass pane") {
        s.add(make_box(), make_glass(1.5f, {0.5f, 0.1f, 2.0f}), translation({0, 1, 1.5f}) * scaling({2.5f, 1.6f, 0.1f}));
    } else if (what == "glass ball") {
        s.add(make_sphere(4), make_glass(1.5f, {0.1f, 0.5f, 1.0f}), translation({-0.8f, 0.7f, 0}) * scaling(vec3(0.7f)));
    } else if (what == "half glass" || what == "half glass with layers") {
        auto m = make_material({0.2f, 0.5f, 0.8f}, 0.4f);
        m.transmission = 0.4f;
        if (what == "half glass with layers") m.clearcoat = 0.8f, m.clearcoat_roughness = 0.2f, m.sheen = 0.5f, m.subsurface = 0.5f;
        s.add(make_sphere(4), m, translation({-0.8f, 0.7f, 0}) * scaling(vec3(0.7f)));
    } else if (what == "mostly glass") {
        auto m = make_material({0.2f, 0.5f, 0.8f}, 0.4f);
        m.transmission = 0.7f;
        s.add(make_sphere(4), m, translation({-0.8f, 0.7f, 0}) * scaling(vec3(0.7f)));
    }
    return s.commit();
}

// Without the filter the fast mode has the light of the path tracer, except for detail below the size of a pixel. The filter
// may take a little from the rare bright paths through glass. L1 tells whether the pattern of a texture, the outline of a
// leaf and the place of what is seen in glass are still there. No pixel may be brighter than what is in the scene allows.
void test_fast_against_reference() {
    std::printf("fast mode against the path tracer\n");
    const auto compare = [](const std::string& label, const Snapshot& snapshot, double tolerance, double l1) {
        auto config = settings(kFastWidth, kFastHeight, 1024, 8);
        config.seed = 77;
        const auto expected = render(*metal, snapshot, config);
        const double level = expected.stats.mean_luminance;
        for (bool denoise : {false, true}) {
            const auto out = render_fast(snapshot, denoise, denoise ? 6 : 32);
            double worst = 0;  // error of any ninth of the image
            for (std::uint32_t part = 0; part < 9; ++part) {
                double difference = 0;
                for (std::uint32_t y = part / 3 * kFastHeight / 3; y < (part / 3 + 1) * kFastHeight / 3; ++y)
                    for (std::uint32_t x = part % 3 * kFastWidth / 3; x < (part % 3 + 1) * kFastWidth / 3; ++x)
                        difference += luminance(out.linear[y * kFastWidth + x] - expected.linear[y * kFastWidth + x]);
                worst = std::max(worst, std::abs(difference) * 9 / (kFastWidth * kFastHeight) / level);
            }
            const double ratio = out.stats.mean_luminance / level, error = relative_l1(out, expected);
            std::printf("  %-16s %s: brightness %.4f, worst part off by %.4f, L1 %.4f, brightest %.2f, expected %.2f\n",
                        label.c_str(), denoise ? "filtered" : "raw     ", ratio, worst, error,
                        static_cast<double>(brightest(out)), static_cast<double>(brightest(expected)));
            CHECK(std::abs(ratio - 1) < tolerance);
            CHECK(worst < 4 * tolerance);
            CHECK(error < l1);
            CHECK(brightest(out) < 3 * brightest(expected));
        }
    };
    for (const char* what : {"nothing", "textures", "wet textures", "wet textures, dull", "wet textures, dullest", "glowing texture", "leaf", "veiled card", "sky", "fog"})
        compare(what, fast_scene(what), 0.005, 0.03);
    for (const char* what : {"glass pane", "glass ball", "half glass", "half glass with layers", "mostly glass"}) compare(what, fast_scene(what), 0.01, 0.06);
    compare("everything", everything(false), 0.01, 0.04);
    compare("everything moves", everything(true), 0.01, 0.04);
}

// One backend for scenes that come and go, as an editor has it. Whatever a scene no longer has must not stay in the image,
// and what it did not have before must not be read from memory that nobody has written.
void test_fast_sequences() {
    std::printf("fast mode, changing scenes\n");
    auto config = settings(kFastWidth, kFastHeight, 1, 8);
    config.mode = hal::RenderMode::kFast;
    const auto run = [&](hal::RenderBackend& backend, const std::vector<Snapshot>& snapshots) {
        hal::RenderOutput out;
        for (std::size_t k = 0; k < snapshots.size(); ++k) {
            config.seed = 5 + static_cast<std::uint32_t>(k);
            config.continues = k > 0;
            backend.upload_snapshot(snapshots[k]);
            backend.render(config, out);
            CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
            CHECK(std::isfinite(out.stats.mean_luminance));
        }
        return out;
    };
    std::vector<Snapshot> scenes;
    for (const char* what : {"fog", "nothing", "glass ball", "sky", "textures", "leaf", "fog"}) scenes.push_back(fast_scene(what));
    for (std::size_t last = 1; last <= scenes.size(); ++last) {
        const auto warm = run(*metal, {scenes.begin(), scenes.begin() + static_cast<std::ptrdiff_t>(last)});
        const auto expected = render(*metal, scenes[last - 1], settings(kFastWidth, kFastHeight, 256, 8));
        near("after a change", warm.stats.mean_luminance / expected.stats.mean_luminance, 1, 0.03);
    }

    // Fog, sky and textures that change while all else stays, with a history of the same kind.
    Stage s;
    auto floor = make_material(vec3(1.0f), 0.8f);
    floor.base_color_tex = s.texture(constant_texture(vec3(0.8f)));
    add_room(s, floor);
    FogDesc fog{};
    fog.density = 0.02f;
    fog.scatter_albedo = vec3(0.9f);
    s.delta.set_fog(fog).set_environment_map(constant_texture(vec3(1.0f)));
    std::vector<Snapshot> frames(4, s.commit());
    fog.density = 0.3f;
    const auto dark = s.session.commit(SceneDelta().set_fog(fog).set_environment_map(constant_texture(vec3(0.05f))));
    frames.insert(frames.end(), 6, dark);
    const auto after = run(*metal, frames);
    const auto expected = render(*metal, dark, settings(kFastWidth, kFastHeight, 256, 8));
    near("six frames after the sky went dark", after.stats.mean_luminance / expected.stats.mean_luminance, 1, 0.02);

    // Paths that end early, on both sides of glass and in fog.
    for (std::uint32_t bounces : {0u, 1u, 2u}) {
        config.max_bounces = bounces;
        const std::vector<Snapshot> still(6, everything(false));
        const auto fast = run(*metal, still), pt = render(*metal, still[0], settings(kFastWidth, kFastHeight, 1024, bounces));
        near("max_bounces " + std::to_string(bounces), fast.stats.mean_luminance / pt.stats.mean_luminance, 1, 0.02);
    }
    config.max_bounces = 8;

    // Profiling only takes the time.
    const std::vector<Snapshot> all(3, everything(true));
    const auto plain = run(*metal, all);
    config.profile = true;
    CHECK(relative_l1(run(*metal, all), plain) == 0.0);
}

void test_rejections() {
    std::printf("rejections\n");
    CHECK(test::throws([&] { io::scene_json("x", *everything(false).state, settings(32, 32, 1, 2), {}); }));

    const auto rejects = [](auto edit) {
        Stage s;
        edit(s);
        return test::throws([&] { s.commit(); });
    };
    CHECK(rejects([](Stage& s) {
        auto m = make_material(vec3(1.0f));
        m.base_color_tex = 0;
        s.material(m);
    }));
    CHECK(rejects([](Stage& s) {
        auto m = make_material(vec3(1.0f));
        m.opacity = 1.5f;
        s.material(m);
    }));
    CHECK(rejects([](Stage& s) { s.texture({2, 2, {1, 1, 1, 1}, {}}); }));
    CHECK(rejects([](Stage& s) { s.delta.set_environment_map({1, 1, {NAN, 1, 1, 1}, {}}); }));
    CHECK(rejects([](Stage& s) {
        Mesh m = make_quad();
        m.uvs = {{0, 0}};
        s.mesh(m);
    }));
    for (float ior : {0.0f, -1.0f, INFINITY, NAN}) CHECK(rejects([&](Stage& s) { s.material(make_material(vec3(1.0f), 0.5f, 0, 1, ior)); }));
    CHECK(rejects([](Stage& s) { s.material(make_material({1, INFINITY, 1})); }));
    CHECK(rejects([](Stage& s) { s.material(make_material(vec3(1.0f), NAN)); }));
    CHECK(rejects([](Stage& s) { s.material(make_emitter({INFINITY, 0, 0})); }));
    CHECK(rejects([](Stage& s) { s.delta.set_environment(vec3(INFINITY)); }));
    for (auto edit : {+[](FogDesc& f) { f.density = -1; }, +[](FogDesc& f) { f.anisotropy_g = 1; },
                      +[](FogDesc& f) { f.scatter_albedo = vec3(2.0f); }})
        CHECK(rejects([&](Stage& s) {
            FogDesc f{};
            edit(f);
            s.delta.set_fog(f);
        }));
}

// A camera that looks along its `up`, or at itself, has no image. It must say so instead of showing an empty scene.
void test_cameras() {
    std::printf("cameras\n");
    auto fast = settings(16, 16, 1, 2);
    fast.mode = hal::RenderMode::kFast;
    for (const Camera& camera : {Camera{{0, 5, 0}, {0, 0, 0}, {0, 1, 0}, 40}, Camera{{0, 5, 0}, {0, 9, 0}, {0, -2, 0}, 40},
                                 Camera{{1, 2, 3}, {1, 2, 3}, {0, 1, 0}, 40}, Camera{{0, 5, 0}, {0, 0, 0}, {0, 0, 0}, 40},
                                 Camera{{0, NAN, 0}, {0, 0, 0}, {0, 0, 1}, 40}, Camera{{0, 5, 0}, {0, 0, 0}, {0, 0, 1}, 180}}) {
        const Snapshot s = make_builtin_scene("cornell").session.commit(SceneDelta().set_camera(camera));
        for (const auto& backend : {metal.get(), cpu.get()}) CHECK(test::throws([&] { render(*backend, s, settings(16, 16, 1, 2)); }));
        metal->upload_snapshot(s);
        hal::RenderOutput out;
        CHECK(test::throws([&] { metal->render(fast, out); }));
    }
    // Straight down is fine with another `up`, and so are cameras of any size.
    for (float size : {1e-3f, 1.0f, 1e4f}) {
        const Snapshot s = make_builtin_scene("cornell").session.commit(
            SceneDelta().set_camera({{0, size, 0}, {0, 0, 0}, {0, 0, -size}, 40}));
        CHECK(!test::throws([&] { render(*metal, s, settings(16, 16, 1, 2)); }));
    }
}

// Vertex normals without a direction, as some exporters write them, stand for none.
void test_zero_normals() {
    std::printf("zero normals\n");
    const auto scene = [](bool zero) {
        Stage s;
        Mesh box = make_box();
        box.normals.clear();
        if (zero) box.normals.assign(box.positions.size(), vec3(0.0f));
        s.add(box, make_material(vec3(0.7f)), rotation_y(0.5f));
        s.add(make_quad(), make_emitter(vec3(8.0f)), translation({0, 2, 1}) * rotation_x(kPi));
        s.delta.set_environment(vec3(0.2f)).set_camera({{0, 1, 4}, {0, 0, 0}, {0, 1, 0}, 40.0f});
        return s.commit();
    };
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()})
        CHECK(relative_l1(render(*backend, scene(true), settings(64, 36, 16, 4)),
                          render(*backend, scene(false), settings(64, 36, 16, 4))) < 1e-5);
    auto fast = settings(64, 36, 1, 4);
    fast.mode = hal::RenderMode::kFast;
    CHECK(relative_l1(render(*metal, scene(true), fast), render(*metal, scene(false), fast)) < 1e-3);
}

}  // namespace

// Every part, or only those that are named. They do not depend on each other.
int main(int argc, char** argv) {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    const std::pair<std::string, void (*)()> parts[] = {
        {"lookup", test_texture_lookup}, {"refraction", test_refraction}, {"arithmetic", test_fog_arithmetic},
        {"distances", test_fog_distances}, {"extremes", test_fog_extremes}, {"textures", test_texture_render},
        {"enclosure", test_enclosure}, {"cutouts", test_cutouts}, {"glass", test_glass}, {"environment", test_environment},
        {"fog", test_fog}, {"everything", test_everything}, {"fast", test_fast_against_reference},
        {"sequences", test_fast_sequences}, {"rejections", test_rejections}, {"cameras", test_cameras},
        {"normals", test_zero_normals},
    };
    for (const auto& [name, run] : parts)
        if (argc == 1 || std::find(argv + 1, argv + argc, name) != argv + argc) run();
    return test::finish();
}
