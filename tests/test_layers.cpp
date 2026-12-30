// Normal maps, coats, sheen, stretched highlights, light below the surface, multiple scattering, rough glass and panes:
// their arithmetic against quadrature, both backends against closed-form results, and the backends against each other.
#include "sora/shared/layered_point.h"
#include "test_util.hpp"

#include <cstring>
#include <memory>
#include <random>

#include "core/scene_builder.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

std::unique_ptr<hal::RenderBackend> metal, cpu;

std::mt19937 rng(11);
float uniform() { return static_cast<float>(rng() >> 8) * 0x1p-24f; }
Sample2 uniform2() { return {uniform(), uniform()}; }
Vec3 direction() {
    const float z = 2 * uniform() - 1, phi = 2 * kPi * uniform(), r = std::sqrt(1 - z * z);
    return {r * std::cos(phi), r * std::sin(phi), z};
}

struct Named {
    const char* name;
    MaterialDesc m;
};

// White, so that whatever is missing from an albedo of one has been lost and whatever exceeds it has been invented.
std::vector<Named> white_materials() {
    std::vector<Named> list;
    const auto add = [&](const char* name, float roughness, float metallic, auto edit) {
        MaterialDesc m = make_material(vec3(1.0f), roughness, metallic);
        edit(m);
        list.push_back({name, m});
    };
    for (float r : {0.3f, 0.5f, 1.0f}) {
        add("coat on paint", r, 0, [](auto& m) { m.clearcoat = 1, m.clearcoat_roughness = 0.4f; });
        add("rough coat on metal", r, 1, [](auto& m) { m.clearcoat = 1, m.clearcoat_roughness = 1; });
        add("sheen", r, 0, [](auto& m) { m.sheen = 1; });
        add("stretched metal", r, 1, [](auto& m) { m.anisotropy = 1; });
        add("compensated metal", r, 1, [](auto& m) { m.multiscatter = 1; });
        add("compensated, stretched metal", r, 1, [](auto& m) { m.multiscatter = 1, m.anisotropy = 0.8f; });
        add("compensated paint", r, 0, [](auto& m) { m.multiscatter = 1; });
        add("wax", r, 0, [](auto& m) { m.subsurface = 1; });
        add("leaf", r, 0, [](auto& m) { m.subsurface = 0.5f, m.thin = 1; });
        add("everything", r, 0.3f, [](auto& m) {
            m.clearcoat = 0.7f, m.clearcoat_roughness = 0.3f, m.sheen = 0.6f, m.anisotropy = 0.5f, m.multiscatter = 1;
            m.subsurface = 0.6f, m.thin = 1;
        });
    }
    return list;
}
MaterialDesc frosted(float roughness, float ior = 1.5f) {
    MaterialDesc m = make_glass(ior);
    m.transmission_roughness = roughness;
    return m;
}

// Integrates pdf and value over all directions and compares both with samples.
struct Lobe {
    double pdf = 0, valid = 0, albedo = 0, sampled = 0, sigma = 0;
};
Lobe integrate(const MaterialDesc& m, Vec3 wo, float eta) {
    Lobe r;
    constexpr int kSteps = 1000;
    for (int a = 0; a < kSteps; ++a)
        for (int b = 0; b < kSteps; ++b) {
            const float z = 2 * (static_cast<float>(a) + 0.5f) / kSteps - 1, s = std::sqrt(1 - z * z);
            const float phi = 2 * kPi * (static_cast<float>(b) + 0.5f) / kSteps;
            const ScatterEval e = eval_surface(m, wo, {s * std::cos(phi), s * std::sin(phi), z}, eta);
            r.pdf += e.pdf;
            r.albedo += e.value.y;
        }
    r.pdf *= 4.0 * kPi / (kSteps * kSteps);
    r.albedo *= 4.0 * kPi / (kSteps * kSteps);
    constexpr int kSamples = 60000;
    double square = 0;
    for (int i = 0; i < kSamples; ++i) {
        const BrdfSample s = sample_surface(m, wo, eta, uniform(), uniform2());
        if (s.pdf <= 0) continue;
        r.valid += 1.0 / kSamples;
        r.sampled += double{s.weight.y} / kSamples;
        square += double{s.weight.y} * s.weight.y / kSamples;
        CHECK(std::abs(length(s.wi) - 1) < 1e-4f);
        CHECK(s.wi.z > 0 || crosses(m));
    }
    r.sigma = std::sqrt(std::max(0.0, square - r.sampled * r.sampled) / kSamples);
    return r;
}

void test_lobes() {
    std::printf("lobes\n");
    double highest = 0, worst_pdf = 0, worst_albedo = 0;
    const auto check = [&](const char* name, const MaterialDesc& m, float cos_o, float phi, float eta) {
        const float s = std::sqrt(1 - cos_o * cos_o);
        const Lobe l = integrate(m, {s * std::cos(phi), s * std::sin(phi), cos_o}, eta);
        const bool good = std::abs(l.pdf - l.valid) < 0.012 && std::abs(l.albedo - l.sampled) < 4 * l.sigma + 0.004 &&
                          l.sampled < 1.002 + 4 * l.sigma;
        if (!good)
            std::printf("  %s roughness %.1f cos %.2f: pdf %.4f valid %.4f, albedo %.4f sampled %.4f +- %.4f\n", name,
                        m.transmission > 0 ? m.transmission_roughness : m.roughness, cos_o, l.pdf, l.valid, l.albedo,
                        l.sampled, l.sigma);
        CHECK(good);
        highest = std::max(highest, l.sampled);
        worst_pdf = std::max(worst_pdf, std::abs(l.pdf - l.valid));
        worst_albedo = std::max(worst_albedo, std::abs(l.albedo - l.sampled));
    };
    for (const Named& n : white_materials())
        for (float cos_o : {0.98f, 0.6f, 0.2f})
            for (float phi : {0.0f, 1.3f}) check(n.name, n.m, cos_o, phi, 1.0f);
    for (float roughness : {0.45f, 0.7f, 1.0f})
        for (float ior : {1.33f, 1.8f})
            for (float cos_o : {0.98f, 0.6f, 0.2f})
                for (float eta : {1 / ior, ior}) check("frosted glass", frosted(roughness, ior), cos_o, 0.4f, eta);
    std::printf("  highest albedo %.4f, pdf off by %.4f, albedo by %.4f at most\n", highest, worst_pdf, worst_albedo);

    // Without any layer this is the BRDF of the reference mode.
    double worst = 0;
    for (float metallic : {0.0f, 0.5f, 1.0f})
        for (int i = 0; i < 2000; ++i) {
            const MaterialDesc m = make_material({0.9f, 0.5f, 0.1f}, 0.2f + 0.8f * uniform(), metallic);
            Vec3 wo = direction(), wi = direction();
            wo.z = std::abs(wo.z) + 1e-3f;
            wi.z = std::abs(wi.z) + 1e-3f;
            wo = normalize(wo);
            wi = normalize(wi);
            const float f = eval_brdf(m, wo, wi).f.y * wi.z;
            worst = std::max<double>(worst, std::abs(eval_layers(m, wo, wi).value.y - f) / f);
        }
    std::printf("  plain surfaces differ from eval_brdf() by %.1e\n", worst);
    CHECK(worst < 1e-5);

    // The largest uniforms, and those at the ends of the lobes.
    for (const Named& n : white_materials())
        for (float u : {0.0f, 0.5f, 0.99999994f, 1.0f}) {
            const BrdfSample s = sample_surface(n.m, normalize(vec3(0.9f, 0.1f, 0.01f)), 1.0f, u, {u, u});
            CHECK(std::isfinite(s.pdf) && std::isfinite(s.weight.x) && s.weight.x >= 0.0f);
        }
}

// What the fast mode makes of the layers: the same surface as eval_layers(), split into two parts, with a density of its own.
void test_split() {
    std::printf("layers of the fast mode\n");
    double worst = 0, worst_color = 0, worst_pdf = 0, worst_mean = 0, low = 1, high = 1;
    std::vector<MaterialDesc> list;
    const auto add = [&](auto change) {
        MaterialDesc m = make_material({0.7f, 0.4f, 0.2f}, 0.5f);
        change(m);
        list.push_back(m);
    };
    add([](auto&) {});
    add([](auto& m) { m.clearcoat = 1, m.clearcoat_roughness = 0.4f; });
    add([](auto& m) { m.clearcoat = 0.6f, m.clearcoat_roughness = 0.3f, m.metallic = 1; });
    add([](auto& m) { m.sheen = 1; });
    add([](auto& m) { m.sheen = 1, m.base_color = vec3(0.0f), m.specular = 0; });
    add([](auto& m) { m.clearcoat = 1, m.clearcoat_roughness = 0.5f, m.base_color = vec3(0.0f), m.specular = 0; });
    add([](auto& m) { m.multiscatter = 1, m.metallic = 1, m.roughness = 0.9f; });
    add([](auto& m) { m.subsurface = 1, m.subsurface_color = {0.9f, 0.3f, 0.2f}; });
    add([](auto& m) { m.subsurface = 0.5f, m.subsurface_color = {0.9f, 0.3f, 0.2f}, m.clearcoat = 0.5f, m.clearcoat_roughness = 0.4f, m.sheen = 0.5f; });
    for (const MaterialDesc& m : list)
        for (float cos_o : {0.98f, 0.5f, 0.15f}) {
            const Vec3 wo{std::sqrt(1 - cos_o * cos_o), 0, cos_o};
            const LayeredBrdf b = layered_brdf(m, wo, kLeastReflected);
            const Vec3 color = layered_diffuse_color(m);
            const auto split = [&](Vec3 wi) {
                const BrdfTerms t = eval_brdf_terms(m, b, wi);
                return (color * t.diffuse + t.specular) * wi.z;
            };
            for (int i = 0; i < 3000; ++i) {
                Vec3 wi = direction();
                wi.z = std::abs(wi.z) + 1e-3f;
                wi = normalize(wi);
                const Vec3 a = split(wi), e = eval_layers(m, wo, wi).value;
                worst = std::max<double>(worst, std::abs(luminance(a) / luminance(e) - 1));
                // Two colours below one surface are mixed as they are on average.
                if (m.subsurface == 0 || m.subsurface == 1)
                    worst_color = std::max<double>(worst_color, max_component(vec3(std::abs(a.x - e.x), std::abs(a.y - e.y), std::abs(a.z - e.z))) / luminance(e));
            }
            for (const LayeredBrdf& lobes : {b, without_diffuse(b)}) {
                double pdf = 0, albedo = 0, valid = 0, mean = 0, square = 0;
                constexpr int kSteps = 500, kSamples = 60000;
                const auto value = [&](Vec3 wi, float& density) {
                    const BrdfTerms t = eval_brdf_terms(m, lobes, wi);
                    density = t.pdf;
                    return double{luminance(color * t.diffuse + t.specular) * wi.z};
                };
                float density = 0;
                for (int x = 0; x < kSteps; ++x)
                    for (int y = 0; y < kSteps; ++y) {
                        const float z = (static_cast<float>(x) + 0.5f) / kSteps, s = std::sqrt(1 - z * z);
                        const float phi = 2 * kPi * (static_cast<float>(y) + 0.5f) / kSteps;
                        albedo += value({s * std::cos(phi), s * std::sin(phi), z}, density) * 2 * kPi / (kSteps * kSteps);
                        pdf += double{density} * 2 * kPi / (kSteps * kSteps);
                    }
                for (int i = 0; i < kSamples; ++i) {
                    const Vec3 wi = sample_direction(lobes, uniform(), uniform2());
                    if (wi.z <= 0) continue;
                    const double v = value(wi, density);
                    if (!(density > 0)) continue;
                    valid += 1.0 / kSamples;
                    mean += v / double{density} / kSamples;
                    square += v / double{density} * v / double{density} / kSamples;
                }
                const double sigma = std::sqrt(std::max(0.0, square - mean * mean) / kSamples);
                worst_pdf = std::max(worst_pdf, std::abs(pdf - valid));
                worst_mean = std::max(worst_mean, std::abs(albedo - mean) - 4 * sigma);
            }
            // Reservoirs choose by a target that has to see every light that contributes.
            const LayeredPoint x = layered_point({0, 0, 0}, {0, 0, 1}, {0, 0, 1}, wo, m);
            for (int i = 0; i < 2000; ++i) {
                Vec3 at = direction() * (1 + 3 * uniform());
                at.z = std::abs(at.z) + 0.05f;
                const Vec3 u = direction() * 0.3f;
                const LightTriangle l = light_triangle(at, u, cross(u, at) * 0.3f, vec3(5.0f), 0.5f);
                const float exact = light_contribution(x, l, 0.3f, 0.3f, 16).target, cheap = light_target(target_point(x), l, 0.3f, 0.3f, 16);
                CHECK(std::isfinite(cheap) && cheap >= 0 && (exact > 0) == (cheap > 0));
                if (exact > 1e-6f) low = std::min(low, double{cheap / exact}), high = std::max(high, double{cheap / exact});
            }
        }
    std::printf("  off by %.1e, in colour by %.1e, pdf by %.4f, albedo by %.4f at most\n", worst, worst_color, worst_pdf, worst_mean);
    std::printf("  targets are %.3f to %.1f times the contribution\n", low, high);
    // As in test_restir.cpp: too low makes bright specks, too high only wastes samples.
    CHECK(low > 0.2);
    CHECK(worst < 1e-4 && worst_color < 1e-4 && worst_pdf < 0.012 && worst_mean < 0.004);
}

void test_albedo_fit() {
    double below = 0, above = 0;
    for (float a : {0.01f, 0.05f, 0.1f, 0.2f, 0.35f, 0.5f, 0.75f, 1.0f})
        for (float cos_o : {0.03f, 0.08f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f}) {
            const Vec3 wo{std::sqrt(1 - cos_o * cos_o), 0, cos_o};
            const float lambda_o = ggx_lambda(wo, a);
            double e = 0;
            constexpr int kSteps = 400;
            for (int i = 0; i < kSteps; ++i)
                for (int j = 0; j < kSteps; ++j) {
                    const Vec3 h = sample_ggx_vndf(wo, a, {(static_cast<float>(i) + 0.5f) / kSteps, (static_cast<float>(j) + 0.5f) / kSteps});
                    const Vec3 wi = h * (2 * dot(wo, h)) - wo;
                    if (wi.z > 0) e += (1 + lambda_o) / (1 + lambda_o + ggx_lambda(wi, a)) / (double{kSteps} * kSteps);
                }
            const double error = double{ggx_albedo(cos_o, a)} / e - 1;
            below = std::min(below, error);
            above = std::max(above, error);
        }
    std::printf("fit of the GGX albedo: %+.2f%% to %+.2f%%\n", 100 * below, 100 * above);
    CHECK(below > -0.002 && above < 0.025);
}

void test_normals() {
    std::printf("normal maps\n");
    for (int i = 0; i < 200000; ++i) {
        const Vec3 ng{0, 0, 1};
        Vec3 wo = direction(), n = direction();
        wo.z = std::abs(wo.z);
        if (i % 3 == 0) wo = normalize(vec3(wo.x, wo.y, wo.z * 0.01f));
        const Vec3 safe = safe_normal(ng, n, wo);
        const Vec3 r = safe * (2 * dot(safe, wo)) - wo;
        CHECK(std::abs(length(safe) - 1) < 1e-4f && dot(safe, wo) > 0.0f && dot(safe, ng) > 0.0f);
        CHECK(r.z > -1e-5f);
        if (n.z > 0 && dot(n, wo) > 0 && (n * (2 * dot(n, wo)) - wo).z > 0.01f) CHECK(safe == n);
    }
    // u along +x and v along +y, for any triangle; mirrored images keep that.
    for (float mirror : {1.0f, -1.0f}) {
        const Vec3 e1{0.3f, 0.1f, 0}, e2{-0.2f, 0.7f, 0};
        const Tangents t = surface_tangents(e1, e2, {mirror * e1.x, e1.y}, {mirror * e2.x, e2.y});
        CHECK(t.valid);
        const Frame f = surface_frame({0, 0, 1}, t);
        CHECK(std::abs(f.s.x - mirror) < 1e-5f && std::abs(f.t.y - 1) < 1e-5f);
    }
    CHECK(!surface_tangents({1, 0, 0}, {0, 1, 0}, {0, 0}, {0, 0}).valid);
    CHECK(!surface_tangents({1, 0, 0}, {0, 1, 0}, {1, 1}, {2, 2}).valid);
    const Vec3 kept = mapped_normal({0, 0, 1}, {0, 0, 1}, {0, 0, 1}, surface_tangents({1, 0, 0}, {0, 1, 0}, {0, 0}, {0, 0}), {1, 0, 0.5f}, 1);
    CHECK((kept == Vec3{0, 0, 1}));

    // A ramp that rises by half a texel per texel towards the right and towards the top.
    TextureDesc ramp{8, 8, {}, {}};
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            const float h = 0.5f + 0.02f * static_cast<float>(x - y);
            ramp.linear.insert(ramp.linear.end(), {h, h, h, 1});
        }
    const Vec3 n = texels(normals_from_height(ramp, 25.0f))[3 * 8 + 3].color * 2.0f - vec3(1.0f);
    CHECK(length(n - normalize(vec3(-0.5f, -0.5f, 1))) < 1e-4f);
}

// --- Images ----------------------------------------------------------------------------------

hal::RenderConfig settings(std::uint32_t size, std::uint32_t spp, std::uint32_t max_bounces) {
    hal::RenderConfig c;
    c.width = c.height = size;
    c.spp = spp;
    c.max_bounces = max_bounces;
    return c;
}
hal::RenderOutput render(hal::RenderBackend& backend, const Program& p, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.upload_snapshot(p.session.current());
    backend.render(config, out);
    CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
    for (Vec3 c : out.linear) CHECK(c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f);
    return out;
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
Mesh mapped_quad() {  // of make_quad(), with u along +x and v along -z
    Mesh m = make_quad();
    m.uvs = {{0, 1}, {0, 0}, {1, 0}, {1, 1}};
    return m;
}
Mesh mapped_sphere() {
    Mesh m = make_sphere(4);
    for (Vec3 p : m.positions) m.uvs.push_back({p.x + 0.3f * p.z, p.y});
    return m;
}
Mesh inside_out(Mesh m) {
    for (std::size_t i = 0; i < m.indices.size(); i += 3) std::swap(m.indices[i + 1], m.indices[i + 2]);
    m.normals.clear();
    return m;
}

// A ball in light that is one from everywhere: from the environment, or from a lamp all around, which is found by light
// samples too.
Program ball(const MaterialDesc& m, bool lamp) {
    Builder b;
    b.instance(b.mesh(mapped_sphere()), b.material(m), identity());
    if (lamp) {
        MaterialDesc glow = make_emitter(vec3(1.0f));
        b.instance(b.mesh(inside_out(make_sphere(2))), b.material(glow), scaling(vec3(9.0f)));
    } else {
        b.delta.set_environment(vec3(1.0f));
    }
    b.delta.set_camera({{0, 0, 4}, {0, 0, 0}, {0, 1, 0}, 24.0f});
    return b.finish();
}

void test_furnaces() {
    std::printf("furnaces\n");
    std::vector<Named> list = white_materials();
    list.push_back({"frosted glass", frosted(0.3f)});
    list.push_back({"rough glass", frosted(0.7f)});
    MaterialDesc half = frosted(0.4f);
    half.transmission = 0.5f;
    half.clearcoat = 1;
    list.push_back({"half glass, coated", half});
    for (const Named& n : list) {
        const auto config = settings(32, 256, 24);
        const double open = render(*metal, ball(n.m, false), config).stats.mean_luminance;
        const double lit = render(*metal, ball(n.m, true), config).stats.mean_luminance;
        std::printf("  %-30s %.4f in the open, %.4f with light samples\n", n.name, open, lit);
        CHECK(open < 1.003 && std::abs(lit - open) < 0.006);
        if (n.m.multiscatter > 0 && n.m.metallic == 1 && n.m.anisotropy == 0) CHECK(open > 0.975);
    }
    MaterialDesc rough = make_material(vec3(1.0f), 1.0f, 1.0f);
    CHECK(render(*metal, ball(rough, false), settings(32, 64, 24)).stats.mean_luminance < 0.75);  // what is made up for
}

Program lit_quad(MaterialDesc m, bool from_behind, const std::vector<Vec3>& normals, std::optional<Vec3> texel) {
    Builder b;
    Mesh quad = mapped_quad();
    quad.normals = normals;
    if (texel) m.normal_tex = b.texture({1, 1, {texel->x, texel->y, texel->z, 1}, {}});
    b.instance(b.mesh(quad), b.material(m), identity());
    const float side = from_behind ? -1.0f : 1.0f;
    b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(8.0f))),
               translation({0.4f, 1.5f * side, 0.2f}) * (from_behind ? identity() : rotation_x(kPi)) * scaling(vec3(0.5f)));
    b.delta.set_camera({{0, 1.2f, 0.9f}, {0, 0, 0}, {0, 1, 0}, 30.0f});
    return b.finish();
}

void test_closed_forms() {
    std::printf("closed forms\n");
    const Vec3 tilted = normalize(vec3(0.3f, 1.0f, -0.2f));  // u is +x and v is -z
    const Vec3 texel = vec3(tilted.x, -tilted.z, tilted.y) * 0.5f + vec3(0.5f);
    const MaterialDesc paint = make_material({0.8f, 0.5f, 0.2f}, 0.4f);
    MaterialDesc leaf = make_material(vec3(0.0f), 1, 0, 0);
    leaf.subsurface = 1;
    leaf.subsurface_color = {0.6f, 0.7f, 0.1f};
    leaf.thin = 1;
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        // A map that is the same everywhere is a mesh with that normal.
        const auto config = settings(48, 32, 1);
        const double normal = relative_l1(render(*backend, lit_quad(paint, false, {}, texel), config),
                                          render(*backend, lit_quad(paint, false, std::vector<Vec3>(4, tilted), {}), config));
        // Light that a leaf lets through is what paint of that colour reflects, with the lamp on the other side.
        const auto many = settings(48, 256, 1);
        const double through = render(*backend, lit_quad(leaf, true, {}, {}), many).stats.mean_luminance;
        const double back = render(*backend, lit_quad(make_material(leaf.subsurface_color, 1, 0, 0), false, {}, {}), many)
                                .stats.mean_luminance;
        std::printf("  %s: normal map vs normals %.1e, through a leaf %.5f vs %.5f\n", backend->name(), normal, through, back);
        CHECK(normal < 1e-5);
        CHECK(through > 0.1 && std::abs(through / back - 1) < 0.004);
    }
}

// A lamp behind a pane, over a floor. Scattered rays alone find it as well, only with more noise.
Program behind_pane(bool thin, float transmission, bool fog) {
    Builder b;
    b.instance(b.mesh(make_quad()), b.material(make_material({0.7f, 0.6f, 0.5f}, 0.5f)), scaling({5, 1, 5}));
    MaterialDesc glass = make_glass(1.5f, {2.5f, 10.0f, 20.0f});
    glass.base_color = {0.95f, 0.9f, 0.9f};
    glass.transmission = transmission;
    glass.thin = thin;
    b.instance(b.mesh(make_box()), b.material(glass), translation({0, 0.9f, 0}) * rotation_z(0.3f) * scaling({4, 0.004f, 4}));
    b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(6.0f))),
               translation({0.2f, 2.2f, 0}) * rotation_x(kPi) * scaling(vec3(1.2f)));
    b.delta.set_camera({{0, 0.35f, 1.6f}, {0, 0, 0}, {0, 1, 0}, 40.0f});
    if (fog) {
        FogDesc f{};
        f.density = 0.1f;
        f.scatter_albedo = vec3(0.9f);
        b.delta.set_fog(f);
    }
    return b.finish();
}

void test_panes() {
    std::printf("panes\n");
    // Light samples do not know that glass moves what is behind it a little, so the pane is thin. How the other backend
    // does is a matter of test_parity().
    for (float transmission : {1.0f, 0.6f}) {
        const auto many = settings(32, 8192, 12), few = settings(32, 16, 12);
        const auto solid = render(*metal, behind_pane(false, transmission, false), many);
        const auto thin = render(*metal, behind_pane(true, transmission, false), many);
        const double ratio = thin.stats.mean_luminance / solid.stats.mean_luminance;
        const double before = relative_l1(render(*metal, behind_pane(false, transmission, false), few), solid);
        const double after = relative_l1(render(*metal, behind_pane(true, transmission, false), few), thin);
        std::printf("  transmission %.1f: %.5f of the light, noise %.1f%% instead of %.1f%%\n", transmission, ratio,
                    100 * after, 100 * before);
        CHECK(std::abs(ratio - 1) < 0.006);
        CHECK(after < 0.5 * before);
    }
    // Fog beyond a pane is lit through it.
    CHECK(render(*metal, behind_pane(true, 1, true), settings(32, 256, 12)).stats.mean_luminance >
          1.02 * render(*metal, behind_pane(false, 1, true), settings(32, 256, 12)).stats.mean_luminance);

    // Straight through both faces of a pane, against the closed form without internal reflections.
    MaterialDesc m = make_glass(1.5f, {0.5f, 0, 0});
    m.thin = 1;
    PaneCrossing c = cross_face(begin_crossing(), m, 1.0f, 1.0f, true);
    CHECK(is_black(end_crossing(c)));  // the light is inside
    c = cross_face(c, m, 1.5f, 1.0f, false);
    CHECK(std::abs(end_crossing(c).x - 0.96f * 0.96f * std::exp(-0.25f)) < 1e-5f && std::abs(end_crossing(c).y - 0.9216f) < 1e-5f);
    CHECK(is_black(end_crossing(cross_face(begin_crossing(), m, 1.0f, 1.0f, false))));
}

// Every technique alone and all of them together: the same paths on both backends.
void test_parity() {
    std::printf("parity\n");
    const auto scene = [](MaterialDesc m, bool bumpy) {
        Builder b;
        if (bumpy) {
            TextureDesc waves{16, 16, {}, {}};
            for (int i = 0; i < 256; ++i) {
                const float h = 0.5f + 0.25f * std::sin(static_cast<float>(i % 16) * kPi / 4) * std::cos(static_cast<float>(i / 16) * kPi / 8);
                waves.linear.insert(waves.linear.end(), {h, h, h, 1});
            }
            m.normal_tex = b.texture(normals_from_height(waves, 2.0f));
        }
        b.instance(b.mesh(mapped_sphere()), b.material(m), translation({0, 1, 0}));
        Mesh floor = mapped_quad();
        for (Vec2& uv : floor.uvs) uv = uv * 4.0f;
        b.instance(b.mesh(floor), b.material(m.transmission > 0 ? make_material(vec3(0.6f)) : m), scaling({6, 1, 6}));
        MaterialDesc pane = make_glass(1.5f, {1, 2, 3});
        pane.thin = 1;
        b.instance(b.mesh(make_box()), b.material(pane), translation({0, 2.6f, 0}) * scaling({3, 0.05f, 3}));
        b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(9.0f))), translation({0.7f, 4, 0.7f}) * rotation_x(kPi));
        b.delta.set_environment(vec3(0.1f)).set_camera({{0, 1.6f, 4.5f}, {0, 0.8f, 0}, {0, 1, 0}, 40.0f});
        return b.finish();
    };
    const auto check = [&](const char* name, float metallic, bool bumpy, auto edit) {
        MaterialDesc m = make_material({0.8f, 0.6f, 0.4f}, 0.4f, metallic);
        edit(m);
        const Program p = scene(m, bumpy);
        const auto config = settings(64, 16, 5);
        const double error = relative_l1(render(*metal, p, config), render(*cpu, p, config));
        std::printf("  %-20s relative L1 %.2e\n", name, error);
        CHECK(error <= 1e-4);
    };
    check("normal map", 0, true, [](auto&) {});
    check("clear coat", 0, false, [](auto& m) { m.clearcoat = 1; });
    check("multiple scattering", 1, false, [](auto& m) { m.multiscatter = 1; });
    check("rough glass", 0, false, [](auto& m) { m.transmission = 1, m.transmission_roughness = 0.4f; });
    check("wax", 0, false, [](auto& m) { m.subsurface = 0.7f; });
    check("leaf", 0, false, [](auto& m) { m.subsurface = 0.7f, m.thin = 1; });
    check("sheen", 0, false, [](auto& m) { m.sheen = 1; });
    check("anisotropy", 1, false, [](auto& m) { m.anisotropy = 0.8f; });
    check("panes only", 0, false, [](auto&) {});
    check("everything", 0.2f, true, [](auto& m) {
        m.clearcoat = 0.5f, m.sheen = 0.5f, m.anisotropy = 0.5f, m.multiscatter = 1, m.subsurface = 0.5f, m.thin = 1;
        m.transmission = 0.3f, m.transmission_roughness = 0.3f;
    });
}

void test_settings() {
    std::printf("settings\n");
    const auto bits = [](auto edit) {
        MaterialDesc m = make_material(vec3(0.5f));
        edit(m);
        return features(*ball(m, false).session.current().state);
    };
    CHECK(bits([](auto&) {}) == 0);
    // What takes part in nothing costs nothing.
    CHECK(bits([](auto& m) { m.thin = 1, m.transmission_roughness = 1, m.normal_strength = 2, m.clearcoat_roughness = 1; }) == 0);
    CHECK(bits([](auto& m) { m.sheen = 0.1f; }) == (kFeatureLayers | kFeatureCoating));
    CHECK(bits([](auto& m) { m.anisotropy = 0.1f; }) == (kFeatureLayers | kFeatureAnisotropy));
    CHECK(bits([](auto& m) { m.subsurface = 0.1f, m.thin = 1; }) == (kFeatureLayers | kFeatureSheets));
    CHECK(bits([](auto& m) { m.transmission = 1, m.transmission_roughness = 0.1f, m.thin = 1; }) == (kFeatureGlass | kFeatureRoughGlass));
    CHECK(bits([](auto& m) { m.transmission = 1, m.thin = 1; }) == (kFeatureGlass | kFeaturePanes));

    const auto rejects = [&](auto edit) { return test::throws([&] { bits(edit); }); };
    CHECK(rejects([](auto& m) { m.clearcoat = 1.5f; }));
    CHECK(rejects([](auto& m) { m.sheen = -0.1f; }));
    CHECK(rejects([](auto& m) { m.anisotropy = NAN; }));
    CHECK(rejects([](auto& m) { m.subsurface_color = {0, 2, 0}; }));
    CHECK(rejects([](auto& m) { m.normal_strength = INFINITY; }));
    CHECK(rejects([](auto& m) { m.thin = 2; }));
    CHECK(rejects([](auto& m) { m.normal_tex = 7; }));

}

// What the fast mode has none of is drawn as the plain material: the very same image, not something in between.
void test_fast_mode() {
    std::printf("fast mode\n");
    auto fast = settings(64, 1, 4);
    fast.mode = hal::RenderMode::kFast;
    const auto same = [&](MaterialDesc layered, const MaterialDesc& plain) {
        const auto a = render(*metal, ball(layered, true), fast), b = render(*metal, ball(plain, true), fast);
        CHECK(a.stats.nan_count + a.stats.inf_count == 0 && a.stats.mean_luminance > 0);
        CHECK(std::equal(a.linear.begin(), a.linear.end(), b.linear.begin(), b.linear.end()));
    };
    const MaterialDesc paint = make_material({0.6f, 0.4f, 0.2f}, 0.4f, 0.3f);
    MaterialDesc layered = paint;
    layered.anisotropy = layered.subsurface = 0.8f;
    layered.thin = 1;
    same(layered, paint);
    same(frosted(0.5f), make_glass(1.5f));
    MaterialDesc pane = make_glass(1.5f);
    pane.thin = 1;
    same(pane, make_glass(1.5f));

    const auto street = render(*metal, make_cinema_rain(), fast);
    CHECK(street.stats.nan_count + street.stats.inf_count == 0 && street.stats.mean_luminance > 0);
}

}  // namespace

// The density that sets the width of texture filters is a part of the image, so the chances of the lobes and what they are
// for are copied here. Neither may follow when sample_surface() learns to draw directions in another way.
double filter_density(const Material& m, Vec3 wo, Vec3 wi, float eta) {
    const double coat = coat_fresnel(m, wo.z), rim = m.sheen * std::pow(1.0 - wo.z, 3), base = (1 - coat) * (1 - rim);
    const double below = base * (1.0 - m.metallic) * (1.0 - fresnel_dielectric(m, wo.z));
    const double inside = below * m.subsurface * luminance(m.subsurface_color);
    const bool sheet = m.thin != 0 && m.subsurface > 0;
    double chance[4] = {coat, base * luminance(fresnel_specular(m, wo.z)),
                        below * (1.0 - m.subsurface) * luminance(m.base_color) + (sheet ? 0 : inside) + (1 - coat) * rim,
                        sheet ? inside : 0};  // coat, specular, diffuse, back
    const double least = 0.1 * (chance[0] + chance[1] + chance[2] + chance[3]);
    double sum = 0;
    for (double& c : chance) sum += c = c > 0 ? std::max(c, least) : 0;
    double density = chance[wi.z < 0 ? 3 : 2] / sum * std::abs(wi.z) / kPi;
    if (wi.z > 0) {
        const Vec3 h = normalize(wo + wi);
        const Widths wide = ggx_widths(m);
        const float a = ggx_alpha(m.clearcoat_roughness);
        density += chance[1] / sum * ggx_d(h, wide) / (4.0 * wo.z * (1.0 + ggx_lambda(wo, wide)));
        density += chance[0] / sum * ggx_d(h, a) / (4.0 * wo.z * (1.0 + ggx_lambda(wo, a)));
    }
    density *= 1.0 - m.transmission;
    if (!rough_glass(m)) return density;
    const bool reflected = wi.z > 0;
    Vec3 h = normalize(reflected ? wo + wi : wo * eta + wi);
    if (h.z < 0) h = -h;
    const float a = ggx_alpha(m.transmission_roughness);
    const double cos_o = dot(wo, h), cos_i = dot(wi, h), mirrored = fresnel_refraction(dot(wo, h), eta).reflectance;
    if (cos_o <= 0 || (reflected ? cos_i <= 0 : cos_i >= 0)) return density;  // no microfacet sends light that way
    const double normal = ggx_d(h, a) * cos_o / ((1.0 + ggx_lambda(wo, a)) * wo.z);
    return density + m.transmission * normal * (reflected ? mirrored / (4 * cos_o)
                                                          : (1 - mirrored) * -cos_i / std::pow(eta * cos_o + cos_i, 2));
}

void test_texture_filter_density() {
    std::vector<Named> list = white_materials();
    for (Named& n : list) n.m.base_color = {0.9f, 0.5f, 0.1f}, n.m.subsurface_color = {0.2f, 0.7f, 0.3f};
    MaterialDesc mixed = list.back().m;
    mixed.transmission = 0.4f;
    mixed.transmission_roughness = 0.5f;
    list.push_back({"mixed with frosted glass", mixed});
    for (float roughness : {0.45f, 0.7f, 1.0f}) list.push_back({"frosted glass", frosted(roughness)});
    double worst = 0;
    for (const Named& n : list)
        for (float eta : {1 / n.m.ior, n.m.ior})
            for (int i = 0; i < 400; ++i) {
                Vec3 wo = direction();
                wo = normalize(vec3(wo.x, wo.y, std::abs(wo.z) + 0.05f));
                const BrdfSample s = sample_surface(n.m, wo, eta, uniform(), uniform2());
                if (s.pdf <= 0) continue;
                const double expected = filter_density(n.m, wo, s.wi, eta), off = std::abs(s.filter_pdf - expected) / expected;
                if (off > 1e-3) std::printf("  %s: %g, expected %g\n", n.name, s.filter_pdf, expected);
                worst = std::max(worst, off);
            }
    std::printf("density for texture filters off by %.2e at most\n", worst);
    CHECK(worst < 1e-3);
}

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    test_lobes();
    test_texture_filter_density();
    test_split();
    test_albedo_fit();
    test_normals();
    test_furnaces();
    test_closed_forms();
    test_panes();
    test_parity();
    test_settings();
    test_fast_mode();
    return test::finish();
}
