// What scanned assets need: images in small formats with smaller versions of themselves, lookups that do not flicker in
// the distance, glTF files with their textures, and edges that catch the light.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>

#include "core/baked_texture.hpp"
#include "core/bevel.hpp"
#include "core/scene_builder.hpp"
#include "glb_arm.hpp"
#include "io/gltf_loader.hpp"
#include "png_file.hpp"
#include "test_util.hpp"

namespace {

using namespace sora;
using namespace sora::scene;
namespace arm = test::arm;

std::unique_ptr<hal::RenderBackend> metal, cpu;

hal::RenderConfig settings(std::uint32_t side, std::uint32_t spp, std::uint32_t bounces, std::uint32_t seed = 1) {
    hal::RenderConfig c;
    c.width = c.height = side;
    c.spp = spp;
    c.max_bounces = bounces;
    c.seed = seed;
    return c;
}

hal::RenderOutput render(hal::RenderBackend& backend, const Snapshot& snapshot, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.upload_snapshot(snapshot);
    backend.render(config, out);
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0);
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

using Bytes = std::vector<std::uint8_t>;
TextureDesc bytes_image(std::uint32_t side, bool srgb, const std::function<std::array<int, 4>(std::uint32_t, std::uint32_t)>& f) {
    TextureDesc t{side, side, {}, {}};
    Bytes& out = srgb ? t.srgb8 : t.unorm8;
    for (std::uint32_t y = 0; y < side; ++y)
        for (std::uint32_t x = 0; x < side; ++x)
            for (int v : f(x, y)) out.push_back(static_cast<std::uint8_t>(v));
    return t;
}
std::array<int, 4> checker(std::uint32_t x, std::uint32_t y) {
    const int v = (x + y) % 2 ? 235 : 20;
    return {v, v, v, 255};
}
// Bumps of a few texels with slopes of about 0.4.
std::array<int, 4> bumps(std::uint32_t x, std::uint32_t y) {
    const auto wave = [](std::uint32_t k) { return std::sin(static_cast<float>(k) * kPi / 2 + 0.7f); };
    const Vec3 n = normalize(vec3(0.55f * wave(x), 0.55f * wave(y), 1.0f));
    const auto byte = [](float v) { return static_cast<int>((0.5f + 0.5f * v) * 255.0f + 0.5f); };
    return {byte(n.x), byte(n.y), byte(n.z), 255};
}

BakedTexture baked(TextureDesc t, TextureUse use) { return bake({std::make_shared<const TextureDesc>(std::move(t)), use}); }

// --- Images ----------------------------------------------------------------------------------

void test_formats() {
    std::printf("formats and levels\n");
    const std::uint32_t side = 512;
    const auto color = baked(bytes_image(side, true, checker), TextureUse::Color);
    const auto packed = bytes_image(side, false, [](std::uint32_t x, std::uint32_t y) {
        return std::array<int, 4>{0, static_cast<int>(x % 256), static_cast<int>(y % 256), 255};
    });
    const auto roughness = baked(packed, TextureUse::Roughness), metallic = baked(packed, TextureUse::Metallic);
    const auto normal = baked(bytes_image(side, false, bumps), TextureUse::Normal);
    CHECK(color.format == TexelFormat::RGBA8 && color.srgb);
    CHECK(roughness.format == TexelFormat::R8 && metallic.format == TexelFormat::R8 && normal.format == TexelFormat::RG8);
    std::uint64_t count = 0;
    for (std::uint32_t k = 0; k < 10; ++k) count += std::uint64_t{level_side(side, k)} * level_side(side, k);
    for (const BakedTexture* t : {&color, &roughness, &metallic, &normal}) {
        CHECK(t->levels.size() == 10 && t->levels.back().size() == bytes_per_texel(t->format));
        const double share = static_cast<double>(t->bytes()) / static_cast<double>(count * sizeof(Texel));
        std::printf("  %u bytes per texel: %.3f of four floats\n", bytes_per_texel(t->format), share);
        CHECK(share <= 0.25);
    }
    // The whole set, smaller versions included, against its three images as they were kept before: floats without any.
    const std::uint64_t set = color.bytes() + roughness.bytes() + metallic.bytes() + normal.bytes();
    std::printf("  set of maps: %.3f of three float images\n", static_cast<double>(set) / (3.0 * side * side * sizeof(Texel)));
    CHECK(static_cast<double>(set) <= 0.25 * 3.0 * side * side * sizeof(Texel));

    // Nothing is rounded that was not rounded before.
    CHECK(baked({1, 1, {0.25f, 0.25f, 0.25f, 1}, {}}, TextureUse::Color).format == TexelFormat::RGBA32F);
    CHECK(baked({1, 1, {0, 300 / 65535.0f, 0, 1}, {}}, TextureUse::Roughness).format == TexelFormat::R16);
    CHECK(baked({1, 1, {0, 77 / 255.0f, 0, 1}, {}}, TextureUse::Roughness).format == TexelFormat::R8);
    CHECK(baked({1, 1, {9, 0, 0, 1}, {}}, TextureUse::Environment).format == TexelFormat::RGBA32F);
    CHECK(baked({4, 4, std::vector<float>(64, 9.0f), {}}, TextureUse::Environment).levels.size() == 1);

    // Compact images hold the same values.
    TextureDesc floats{2, 1, {0, 1 / 255.0f, 77 / 255.0f, 1, 1, 0, 0, 0}, {}};
    const TextureDesc small = compact(floats);
    CHECK(small.linear.empty() && small.unorm8 == (Bytes{0, 1, 77, 255, 255, 0, 0, 0}));
    CHECK(texels(small)[0].color == texels(floats)[0].color);
    floats.linear[0] = 0.3f;
    CHECK(!compact(floats).linear.empty());
}

float value(const BakedTexture& t, std::size_t level, std::size_t i, std::size_t channel) {
    const std::uint32_t channels = channels_of(t.format), size = bytes_per_texel(t.format) / channels;
    const std::uint8_t* p = &t.levels[level][(i * channels + channel) * size];
    if (size == 1) return static_cast<float>(*p) / 255.0f;
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

void test_means() {
    std::printf("means\n");
    // Sides that halving does not divide: the last level is the mean of everything all the same.
    TextureDesc odd{7, 5, {}, {}};
    double sum = 0, squares = 0;
    std::mt19937 random(3);
    for (int i = 0; i < 35; ++i) {
        const float v = std::uniform_real_distribution<float>(0.05f, 1.0f)(random);
        odd.linear.insert(odd.linear.end(), {v, v, v, 1.0f});
        sum += v / 35.0;
        squares += std::pow(v, 4) / 35.0;
    }
    const auto color = baked(odd, TextureUse::Color), metallic = baked(odd, TextureUse::Metallic),
               roughness = baked(odd, TextureUse::Roughness);
    CHECK(color.levels.size() == 3 && color.levels[1].size() == 3 * 2 * 16);
    CHECK(std::abs(value(color, 2, 0, 0) - sum) < 1e-5 && std::abs(value(metallic, 2, 0, 0) - sum) < 1e-5);
    CHECK(std::abs(value(roughness, 2, 0, 0) - std::pow(squares, 0.25)) < 1e-5);  // the mean of alpha^2

    // What is not there has no colour: the red of transparent texels does not show.
    const auto leaf = baked({2, 1, {0, 0.5f, 0, 1, 1, 0, 0, 0}, {}}, TextureUse::Color);
    CHECK(value(leaf, 1, 0, 0) < 2e-3f && std::abs(value(leaf, 1, 0, 1) - 0.5f) < 1e-3f);
    CHECK(value(leaf, 1, 0, 3) == 0.5f);

    // Colours are averaged as light, not as bytes.
    const auto black_and_white = baked({2, 1, {}, {0, 0, 0, 255, 255, 255, 255, 255}}, TextureUse::Color);
    CHECK(black_and_white.levels[1][0] == 188);

    // Normals: flat ones do not spread at all, others by the variance of their slopes.
    const auto flat = baked(bytes_image(8, false, [](auto, auto) { return std::array<int, 4>{128, 128, 255, 255}; }), TextureUse::Normal);
    CHECK(std::all_of(flat.spread[0].begin(), flat.spread[0].end(), [](std::uint8_t s) { return s <= 5; }));
    const auto waves = baked(bytes_image(64, false, bumps), TextureUse::Normal);
    double slopes = 0;
    for (std::uint32_t i = 0; i < 16; ++i) {
        const auto c = bumps(i % 4, i / 4);
        slopes += (std::pow((c[0] - 127.5) / (c[2] - 127.5), 2) + std::pow((c[1] - 127.5) / (c[2] - 127.5), 2)) / 16.0;
    }
    const auto kept = [](std::uint8_t s) { return static_cast<double>(spread_of_stored(static_cast<float>(s) / 255.0f)); };
    const double spread = kept(waves.spread.back()[0]);
    std::printf("  spread %.4f, variance of the slopes %.4f\n", spread, slopes);  // both axes together, which is alpha^2
    CHECK(std::abs(spread / slopes - 1) < 0.25);

    // Steep ones as well, where the spread is above one: a gentle normal_strength makes it a visible roughness again.
    const auto steep = [](std::uint32_t x, std::uint32_t) {
        return std::array<int, 4>{x % 2 ? 248 : 8, 128, 170, 255};  // 70 degrees to either side
    };
    const auto ridges = baked(bytes_image(8, false, steep), TextureUse::Normal);
    const double z = (170 - 127.5) / std::hypot(120.0, 0.5, 170 - 127.5), exact = 2 * (1 - z) / z;
    std::printf("  spread of steep ridges %.3f, exactly %.3f\n", kept(ridges.spread[0][0]), exact);
    CHECK(exact > 3 && std::abs(kept(ridges.spread[0][0]) / exact - 1) < 0.03);
    MaterialDesc m = make_material(vec3(0.5f), 0.1f);
    m.normal_strength = 0.3f;
    const double rough = std::pow(static_cast<double>(with_spread(m, static_cast<float>(kept(ridges.spread[0][0]))).roughness), 4);
    CHECK(std::abs(rough / (1e-4 + 0.09 * exact) - 1) < 0.03);
}

// Every use of the same image has its own version, and none is made twice.
void test_views_and_budget() {
    std::printf("views and memory\n");
    Builder b;
    const auto orm = b.texture(bytes_image(256, false, checker));
    MaterialDesc m = make_material(vec3(1.0f), 1.0f, 1.0f);
    m.roughness_tex = m.metallic_tex = orm;
    b.material(m);
    m.base_color_tex = orm;
    b.instance(b.mesh(box_mapped(make_quad())), b.material(m), identity());
    b.delta.set_environment(vec3(1.0f));
    Program p = b.finish();
    const auto views = texture_views(*p.session.current().state);
    CHECK(views.list.size() == 4 && !views.list[kEnvironmentView].image);  // and roughness, metallic, colour
    CHECK(views.materials[0].roughness_tex == views.materials[1].roughness_tex);
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        const auto first = backend->upload_snapshot(p.session.current());
        CHECK(first.texture_bytes == (1 + 1 + 4) * (std::uint64_t{4} * 256 * 256 - 1) / 3);
        const auto again = backend->upload_snapshot(p.session.commit(SceneDelta().set_environment(vec3(0.5f)).set_material({0, 1}, m)));
        CHECK(again.texture_bytes == 0);
    }

    // Images count against the budget of the GPU, before any of them is made, and a refusal changes nothing.
    setenv("SORA_MAX_GPU_MIB", "48", 1);
    auto small = hal::make_metal_backend();
    unsetenv("SORA_MAX_GPU_MIB");
    small->upload_snapshot(p.session.current());
    std::string message;
    try {
        small->upload_snapshot(p.session.commit(SceneDelta().set_texture({orm, 1}, bytes_image(4096, false, checker))));
    } catch (const std::exception& e) {
        message = e.what();
    }
    std::printf("  %s\n", message.c_str());
    CHECK(message.find("texture") != std::string::npos && message.find("budget") != std::string::npos);
    hal::RenderOutput out;
    small->render(settings(16, 1, 1), out);
    CHECK(out.stats.mean_luminance > 0);
}

// --- Lookups ---------------------------------------------------------------------------------

void test_footprints() {
    std::printf("footprints\n");
    // One texel per unit of length. Seen from above a cone covers a circle, from the side a long ellipse.
    const TriangleMap plane{{1, 0, 0}, {0, 0, -1}, {0.01f, 0}, {0, 0.01f}};
    const TextureFootprint above = cone_footprint(plane, {0, -1, 0}, 4.0f, true, -1.0f);
    const Extent circle = footprint_extent(above, 100, 100);
    CHECK(std::abs(circle.major - 4) < 1e-3f && std::abs(circle.minor - 4) < 1e-3f);
    CHECK(footprint_taps(above, 100, 100).count == 1 && std::abs(footprint_level(above, 100, 100, 7, 1) - 2) < 1e-3f);
    const Vec3 slanted = normalize(vec3(std::sqrt(15.0f), -1, 0));  // a cosine of 1/4
    const TextureFootprint side = cone_footprint(plane, slanted, 4.0f, true, -1.0f);
    const Extent ellipse = footprint_extent(side, 100, 100);
    CHECK(std::abs(ellipse.major - 16) < 1e-2f && std::abs(ellipse.minor - 4) < 1e-3f);
    const Taps taps = footprint_taps(side, 100, 100);
    CHECK(taps.count == 4 && std::abs(std::abs(taps.step.x) - 0.16f) < 1e-3f && std::abs(taps.step.y) < 1e-4f);
    CHECK(std::abs(footprint_level(side, 100, 100, 7, 4) - 2) < 1e-3f);
    CHECK(footprint_extent(cone_footprint(plane, slanted, 4.0f, false, -1.0f), 100, 100).major < 4.01f);
    // Nothing smaller than a texel is filtered, and nothing leaves the image, whatever comes in.
    CHECK(footprint_level(cone_footprint(plane, slanted, 0.2f, true, -1.0f), 100, 100, 7, 1) == 0.0f);
    for (float width : {0.0f, 1e30f, INFINITY, NAN})
        for (Vec3 d : {Vec3{0, -1, 0}, Vec3{1, 0, 0}}) {
            const TextureFootprint f = cone_footprint(plane, d, width, true, -1.0f);
            const Taps t = footprint_taps(f, 100, 100);
            const float level = footprint_level(f, 100, 100, 7, t.count);
            CHECK(t.count >= 1 && t.count <= 8 && level >= 0.0f && level <= 6.0f);
        }

    // Without a spread the surface stays what it is, and a stronger map spreads more.
    MaterialDesc m = make_material(vec3(0.5f), 0.3f);
    CHECK(with_spread(m, 0.0f) == m);
    CHECK(std::abs(fourth_power(with_spread(m, 0.04f).roughness) - (0.0081f + 0.04f)) < 1e-5f);
    m.normal_strength = 2;
    CHECK(std::abs(fourth_power(with_spread(m, 0.04f).roughness) - (0.0081f + 0.16f)) < 1e-5f);
}

// A frame that is rendered in parts has as many samples as one that is not, so its textures are no blurrier.
void test_parts() {
    struct Recorder final : hal::RenderBackend {
        std::vector<float> scales;
        std::shared_ptr<const SceneState> state;
        const char* name() const override { return "recorder"; }
        hal::UploadStats upload_snapshot(const Snapshot& s) override { return state = s.state, hal::UploadStats{}; }
        void render(const hal::RenderConfig& c, hal::RenderOutput& out) override {
            scales.push_back(hal::make_frame_params(c, *state, 0).cone_scale);
            out.linear.assign(std::size_t{c.width} * c.height, vec3(0.0f));
        }
    } recorder;
    Builder b;
    b.instance(b.mesh(make_quad()), b.material(make_material(vec3(0.5f))), identity());
    Program p = b.finish();
    hal::RenderOutput out;
    hal::render_in_steps(recorder, p.session, settings(4, 64, 1), 8, [](float, float) { return SceneDelta{}; }, out);
    CHECK(recorder.scales == std::vector<float>(8, 0.125f));

    // The number of samples that the filter reckons with can be held still, at less and at more than there are.
    hal::RenderConfig c = settings(4, 64, 1);
    const auto scale = [&](std::uint32_t spp, std::uint32_t filter_spp) {
        c.spp = spp;
        c.texture_filter_spp = filter_spp;
        return hal::make_frame_params(c, *recorder.state, 0).cone_scale;
    };
    CHECK(scale(16, 0) == 0.25f && scale(64, 0) == 0.125f && scale(64, 64) == 0.125f);
    for (std::uint32_t spp : {1u, 7u, 16u, 1024u}) CHECK(scale(spp, 16) == 0.25f);
    recorder.scales.clear();
    c.spp = 64;
    hal::render_in_steps(recorder, p.session, c, 8, [](float, float) { return SceneDelta{}; }, out);
    CHECK(recorder.scales == std::vector<float>(8, 0.25f));
    c.texture_filter = false;
    CHECK(scale(64, 16) == 0.0f);
}

Program floor_scene(bool pattern, bool bumpy) {
    Builder b;
    MaterialDesc m = make_material(vec3(0.9f), bumpy ? 0.12f : 1.0f, bumpy ? 1.0f : 0.0f, bumpy ? 1.0f : 0.0f);
    if (pattern) m.base_color_tex = b.texture(bytes_image(64, true, checker));
    if (bumpy) m.normal_tex = b.texture(bytes_image(64, false, bumps));
    Mesh floor = box_mapped(make_quad(), {60, 1, 60});
    b.instance(b.mesh(floor), b.material(m), identity());
    b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(6.0f))),
               translation({0, 9, -12}) * rotation_x(kPi) * scaling({6, 1, 6}));
    b.delta.set_environment(bumpy ? vec3(0.02f) : vec3(1.0f)).set_camera({{0, 2.0f, 12}, {0, 0, 0}, {0, 1, 0}, 40.0f});
    return b.finish();
}

// Mean squared error against the image without any filter and with many samples, over the pixels of the floor.
double error_against(const std::vector<Vec3>& reference, Program& p, bool filter, std::uint32_t spp) {
    double sum = 0;
    constexpr int kSeeds = 6;
    for (std::uint32_t seed = 1; seed <= kSeeds; ++seed) {
        hal::RenderConfig c = settings(96, spp, 2, seed);
        c.texture_filter = filter;
        const auto out = render(*metal, p.session.current(), c);
        for (std::size_t i = 96 * 40; i < out.linear.size(); ++i) {
            const double d = static_cast<double>(luminance(out.linear[i]) - luminance(reference[i]));
            sum += d * d / static_cast<double>(kSeeds * (out.linear.size() - 96 * 40));
        }
    }
    return sum;
}

void test_distance() {
    std::printf("patterns in the distance\n");
    for (bool bumpy : {false, true}) {
        Program p = floor_scene(!bumpy, bumpy);
        hal::RenderConfig c = settings(96, 4096, 2, 77);
        c.texture_filter = false;
        const auto exact = render(*metal, p.session.current(), c);
        const std::vector<Vec3> reference(exact.linear.begin(), exact.linear.end());
        const double with = error_against(reference, p, true, 1), without = error_against(reference, p, false, 1);
        const double share = with / without;
        std::printf("  %s: squared error %.5f with the filter, %.5f without (%.2f)\n", bumpy ? "bumps" : "checker", with, without, share);
        CHECK(share < (bumpy ? 0.75 : 0.5));
        // The more samples, the less there is for the filter to do: the image goes to the one without it.
        c.seed = 78;
        const auto difference_at = [&](std::uint32_t spp) {
            c.spp = spp;
            c.texture_filter = true;
            const auto filtered = render(*metal, p.session.current(), c);
            c.texture_filter = false;
            const auto plain = render(*metal, p.session.current(), c);  // the same paths, so most of the noise cancels out
            return std::pair{std::abs(filtered.stats.mean_luminance / plain.stats.mean_luminance - 1), relative_l1(filtered, plain)};
        };
        const auto [few_mean, few] = difference_at(64);
        const auto [many_mean, many] = difference_at(4096);
        std::printf("  filter against none: mean %.2f%%, pixels %.4f with 64 samples; %.2f%%, %.4f with 4096\n", 100 * few_mean, few,
                    100 * many_mean, many);
        CHECK(bumpy ? many_mean < 0.3 * few_mean && many < 0.3 * few : many_mean < 1e-3 && many < 5e-3);
        // Both backends take the same lookups.
        const double parity = relative_l1(render(*metal, p.session.current(), settings(64, 4, 3)),
                                          render(*cpu, p.session.current(), settings(64, 4, 3)));
        std::printf("  parity %.2e\n", parity);
        CHECK(parity < 1e-3);
    }
}

// The fast mode averages over the pixel, too. Highlights of a surface that is smooth and rough in turns are as wide as the
// mean of alpha^2 says, which the mean of the roughness is not.
void test_fast_mode() {
    std::printf("fast mode\n");
    Builder b, plain;
    const int low = 26, high = 230;
    const double alpha2 = 0.5 * (std::pow(low / 255.0, 4) + std::pow(high / 255.0, 4));
    const auto build = [&](Builder& s, bool textured) {
        MaterialDesc m = make_material(vec3(0.8f), textured ? 1.0f : static_cast<float>(std::pow(alpha2, 0.25)), 1.0f);
        if (textured)
            m.roughness_tex = s.texture(bytes_image(256, false, [&](std::uint32_t x, std::uint32_t y) {
                return std::array<int, 4>{0, (x + y) % 2 ? low : high, 0, 255};
            }));
        s.instance(s.mesh(box_mapped(make_quad(), {60, 1, 60})), s.material(m), identity());
        s.delta.set_environment(vec3(0.3f)).set_camera({{0, 14, 0}, {0, 0, 0}, {0, 0, -1}, 60.0f});
        s.instance(s.mesh(make_quad()), s.material(make_emitter(vec3(20.0f))), translation({2, 15, 0}) * rotation_x(kPi));
        return s.finish();
    };
    auto config = settings(64, 4, 1);
    config.mode = hal::RenderMode::kFast;
    const auto a = render(*metal, build(b, true).session.current(), config), c = render(*metal, build(plain, false).session.current(), config);
    const double difference = relative_l1(a, c);
    std::printf("  mixed roughness against its mean: %.4f\n", difference);
    CHECK(difference < 0.01);

    // Metallic textures reach the lit pixels.
    const auto half_metal = [&](bool textured) {
        Builder s;
        MaterialDesc m = make_material({0.9f, 0.5f, 0.2f}, 0.5f, textured ? 1.0f : 51 / 255.0f);
        if (textured) m.metallic_tex = s.texture(bytes_image(4, false, [](auto, auto) { return std::array<int, 4>{9, 99, 51, 255}; }));
        s.instance(s.mesh(box_mapped(make_quad(), {8, 1, 8})), s.material(m), identity());
        s.instance(s.mesh(make_quad()), s.material(make_emitter(vec3(20.0f))), translation({0, 3, 0}) * rotation_x(kPi));
        s.delta.set_camera({{0, 3, 5}, {0, 0, 0}, {0, 1, 0}, 40.0f});
        return s.finish();
    };
    CHECK(relative_l1(render(*metal, half_metal(true).session.current(), config),
                      render(*metal, half_metal(false).session.current(), config)) < 2e-3);
}

// --- glTF ------------------------------------------------------------------------------------

Bytes png(const std::filesystem::path& directory, const TextureDesc& t) {
    const std::string path = (directory / "image.png").string();
    io::write_png(path, t.width, t.height, t.srgb8.empty() ? t.unorm8 : t.srgb8);
    std::ifstream file(path, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(file), {});
}

std::string base64(const Bytes& data) {
    static const char* kDigits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (std::size_t i = 0; i < data.size(); i += 3) {
        const std::uint32_t v = static_cast<std::uint32_t>(data[i]) << 16 | (i + 1 < data.size() ? data[i + 1] : 0u) << 8 |
                                (i + 2 < data.size() ? data[i + 2] : 0u);
        for (std::size_t k = 0; k < 4; ++k) out += k <= data.size() - i ? kDigits[v >> (18 - 6 * k) & 63] : '=';
    }
    return out;
}

void test_gltf(const std::filesystem::path& directory) {
    std::printf("glTF textures\n");
    // Different values in every texel and channel, so that nothing can be mixed up unnoticed.
    const TextureDesc color = bytes_image(4, true, [](std::uint32_t x, std::uint32_t y) {
        return std::array<int, 4>{static_cast<int>(60 + 50 * x), static_cast<int>(40 + 60 * y), 90, 255};
    });
    const TextureDesc orm = bytes_image(4, false, [](std::uint32_t x, std::uint32_t y) {
        return std::array<int, 4>{250, static_cast<int>(80 + 40 * x), static_cast<int>(80 * y), 255};
    });
    const TextureDesc normal = bytes_image(4, false, [](std::uint32_t x, std::uint32_t) {
        return x % 2 ? std::array<int, 4>{166, 128, 249, 255} : std::array<int, 4>{128, 90, 249, 255};
    });
    const auto file = [&](const std::string& material, const std::string& images, const std::string& extra = "",
                          const std::string& attributes = "") {
        arm::Glb g;
        g.add(std::vector<float>{-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0}, 5126, "VEC3", 3);
        g.add(std::vector<float>{0, 1, 1, 1, 1, 0, 0, 0}, 5126, "VEC2", 2);  // v = 0 is the upper edge
        g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
        const Bytes c = png(directory, color), o = png(directory, orm), n = png(directory, normal);
        g.add(c, 5121, "SCALAR", 1);
        g.add(o, 5121, "SCALAR", 1);
        g.add(n, 5121, "SCALAR", 1);
        const std::string path = (directory / "maps.glb").string();
        arm::write(path, g.finish(extra + "\"images\":[" + (images.empty() ? "{\"bufferView\":3,\"mimeType\":\"image/png\"},"
                                  "{\"bufferView\":4,\"mimeType\":\"image/png\"},{\"bufferView\":5,\"mimeType\":\"image/png\"}" : images) +
                                  "],\"textures\":[{\"source\":0},{\"source\":1},{\"source\":2}],\"materials\":[{" + material + "}],"
                                  "\"nodes\":[{\"mesh\":0}],\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":1" + attributes + "},"
                                  "\"indices\":2,\"material\":0}]}]"));
        return io::load_gltf(path);
    };
    const std::string maps = "\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicRoughnessTexture\":{\"index\":1},"
                             "\"roughnessFactor\":0.9,\"metallicFactor\":0.8},\"normalTexture\":{\"index\":2,\"scale\":0.5}";
    const auto gltf = file(maps, "");
    for (const std::string& w : gltf.data->warnings) std::printf("  (%s)\n", w.c_str());
    const auto& state = *gltf.program.session.current().state;
    const Material& m = *state.materials[0].value;
    CHECK(m.roughness_tex != kNoTexture && m.roughness_tex == m.metallic_tex && m.normal_strength == 0.5f);
    CHECK(m.roughness == 0.9f && m.metallic == 0.8f && m.opacity == 1.0f && m.alpha_cutoff == 0.0f);
    CHECK(state.textures[m.base_color_tex].value->data->srgb8 == color.srgb8);
    CHECK(state.textures[m.roughness_tex].value->data->unorm8 == orm.unorm8);
    CHECK(state.textures[m.normal_tex].value->data->unorm8 == normal.unorm8);
    const auto views = texture_views(state);
    const BakedTexture rough = bake(views.list[views.materials[0].roughness_tex]), metallic = bake(views.list[views.materials[0].metallic_tex]);
    for (std::size_t i = 0; i < 16; ++i) CHECK(rough.levels[0][i] == orm.unorm8[i * 4 + 1] && metallic.levels[0][i] == orm.unorm8[i * 4 + 2]);

    // The file against the same scene by hand.
    const auto lit = [&](const Program& from) {
        Program p = from;
        SceneDelta d;
        const auto quad = p.session.reserve_mesh();
        const auto light = p.session.reserve_material();
        const auto lamp = p.session.reserve_instance();
        d.set_mesh(quad, make_quad()).set_material(light, make_emitter(vec3(12.0f)));
        d.set_instance(lamp, {quad, light, still(translation({0.5f, 1.2f, 2.0f}) * rotation_x(kPi / 2 + 2.4f)), true});
        d.set_environment(vec3(0.2f)).set_camera({{0, 0, 3.0f}, {0, 0, 0}, {0, 1, 0}, 45.0f});
        return p.session.commit(d);
    };
    Builder b;
    MaterialDesc same = make_material(vec3(1.0f), 0.9f, 0.8f);
    same.base_color_tex = b.texture(color);
    same.roughness_tex = same.metallic_tex = b.texture(orm);
    same.normal_tex = b.texture(normal);
    same.normal_strength = 0.5f;
    b.instance(b.mesh({{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}, {}, {0, 1, 2, 0, 2, 3}, {{0, 0}, {1, 0}, {1, 1}, {0, 1}}}),
               b.material(same), identity());
    const auto from_file = lit(gltf.program), by_hand = lit(b.finish());
    const auto on_metal = render(*metal, from_file, settings(64, 8, 3));
    const double against_cpu = relative_l1(on_metal, render(*cpu, from_file, settings(64, 8, 3)));
    const double against_hand = relative_l1(on_metal, render(*metal, by_hand, settings(64, 8, 3)));
    std::printf("  metal against cpu %.2e, against the scene by hand %.2e\n", against_cpu, against_hand);
    CHECK(against_cpu < 1e-4 && against_hand < 1e-6);
    // Red grows to the right and green downwards in the image, as they do on the wall.
    const auto out = render(*metal, by_hand, settings(64, 64, 1));
    CHECK(out.linear[32 * 64 + 48].x > 1.5f * out.linear[32 * 64 + 16].x);
    CHECK(out.linear[48 * 64 + 32].y > 1.5f * out.linear[16 * 64 + 32].y);

    // Images as files and inside the JSON, but never from outside of the directory.
    std::filesystem::create_directories(directory / "textures");
    const Bytes data = png(directory, color);
    std::ofstream(directory / "textures" / "a color.png", std::ios::binary).write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    const std::string only_color = "\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}}";
    const auto loads = [&](const std::string& image) {
        const auto scene = file(only_color, "{" + image + "},{},{}");
        const auto& s = *scene.program.session.current().state;
        return s.textures[s.materials[0].value->base_color_tex].value->data->srgb8 == color.srgb8;
    };
    CHECK(loads("\"uri\":\"textures/a%20color.png\""));
    CHECK(loads("\"uri\":\"data:image/png;base64," + base64(data) + "\""));
    for (const char* bad : {"\"uri\":\"../image.png\"", "\"uri\":\"/etc/hosts\"", "\"uri\":\"none.png\"", "\"bufferView\":99", "\"bufferView\":0", ""})
        CHECK(test::throws([&] { loads(bad); }));

    // Alpha counts only where the material says so.
    const auto alpha = [&](const std::string& mode) {
        const auto scene = file("\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,0.5]}" + mode, "");
        return *scene.program.session.current().state->materials[0].value;
    };
    CHECK(alpha("").opacity == 1.0f);
    CHECK(alpha(",\"alphaMode\":\"BLEND\"").opacity == 0.5f && alpha(",\"alphaMode\":\"BLEND\"").alpha_cutoff == 0.0f);
    CHECK(alpha(",\"alphaMode\":\"MASK\"").alpha_cutoff == 0.5f && alpha(",\"alphaMode\":\"MASK\",\"alphaCutoff\":0.2").alpha_cutoff == 0.2f);
    CHECK(test::throws([&] { alpha(",\"alphaMode\":\"GLOW\""); }));

    // Without alphaMode there are no holes, whatever the image says and however it is kept, and no colour is lost.
    const auto deep = [&](const std::vector<std::uint16_t>& samples, const std::string& mode) {
        const Bytes bytes = test::png_file(2, 1, 16, 6, 0.0, test::big_endian(samples));
        const auto scene = file("\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}}" + mode,
                                "{\"uri\":\"data:image/png;base64," + base64(bytes) + "\"},{\"bufferView\":4},{\"bufferView\":5}");
        const auto& s = *scene.program.session.current().state;
        return std::pair{*s.textures[s.materials[0].value->base_color_tex].value, features(s)};
    };
    const std::vector<std::uint16_t> white_and_black = {65535, 65535, 65535, 0, 0, 0, 0, 0};
    const auto [solid, solid_features] = deep(white_and_black, "");
    CHECK(solid.data->unorm8 == (Bytes{255, 255, 255, 255, 0, 0, 0, 255}));
    CHECK(!solid.translucent && (solid_features & kFeatureCutouts) == 0);
    const auto [sheer, sheer_features] = deep(white_and_black, ",\"alphaMode\":\"BLEND\"");
    CHECK(sheer.translucent && (sheer_features & kFeatureCutouts) != 0);
    const auto [painted, painted_features] = deep({40000, 20000, 65535, 0, 40000, 20000, 65535, 65535}, "");
    const std::vector<Texel> both = texels(*painted.data);
    CHECK(both[0].alpha == 1.0f && both[0].color.x > 0.3f && length(both[0].color - both[1].color) < 1e-6f);
    CHECK((painted_features & kFeatureCutouts) == 0);

    // Whatever is left out is said.
    const auto says = [](const io::GltfScene& scene, const std::string& what) {
        const auto& list = scene.data->warnings;
        return std::count_if(list.begin(), list.end(), [&](const std::string& w) { return w.find(what) != std::string::npos; });
    };
    const auto mirror = file("\"extensions\":{\"KHR_materials_ior\":{\"ior\":0}}", "");
    CHECK(says(mirror, "ior of 0") == 1 && mirror.program.session.current().state->materials[0].value->ior == 1.5f);
    CHECK(says(file("\"extensions\":{\"KHR_materials_ior\":{\"ior\":1.3}}", ""), "ior") == 0);
    CHECK(says(gltf, "TANGENT") == 0 && says(file(maps, "", "", ",\"TANGENT\":0"), "TANGENT") == 1);
    CHECK(says(file("\"doubleSided\":true", "", "", ",\"TANGENT\":0"), "TANGENT") == 0);  // nobody needs them
    const auto warnings = file("\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0,\"texCoord\":0}},\"normalTexture\":{\"index\":2,\"texCoord\":1}",
                               "").data->warnings;
    CHECK(std::any_of(warnings.begin(), warnings.end(), [](const std::string& w) { return w.find("texture coordinates") != std::string::npos; }));
}

// --- Bevels ----------------------------------------------------------------------------------

struct Shape {
    double area = 0, volume = 0;
    std::size_t open = 0;  // sides without exactly one opposite one
    bool sound = true;     // finite, unit normals on the side of the face, no empty triangles
};
Shape measure(const Mesh& m) {
    Shape s;
    std::map<std::array<float, 6>, int> sides;
    CHECK(m.normals.size() == m.positions.size());
    for (std::size_t i = 0; i < m.indices.size(); i += 3) {
        const Vec3 p[3] = {m.positions[m.indices[i]], m.positions[m.indices[i + 1]], m.positions[m.indices[i + 2]]};
        const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
        s.area += 0.5 * length(n);
        s.volume += dot(p[0], n) / 6.0;
        if (!(length(n) > 0)) s.sound = false;
        for (std::size_t k = 0; k < 3; ++k) {
            const Vec3 a = p[k], b = p[(k + 1) % 3], shading = m.normals[m.indices[i + k]];
            if (!(std::abs(length(shading) - 1) < 1e-4f && dot(shading, n) > 0.25f * length(n))) s.sound = false;
            ++sides[{a.x, a.y, a.z, b.x, b.y, b.z}];
        }
    }
    for (const auto& [side, count] : sides) {
        const auto back = sides.find({side[3], side[4], side[5], side[0], side[1], side[2]});
        if (count != 1 || back == sides.end() || back->second != 1) ++s.open;
    }
    return s;
}

// A prism along y over a counter-clockwise outline seen from above, its ends given as triangles of the outline.
Mesh prism(const std::vector<Vec2>& outline, const std::vector<std::uint32_t>& ends) {
    Mesh m;
    const auto n = static_cast<std::uint32_t>(outline.size());
    for (float y : {0.0f, 1.0f})
        for (Vec2 p : outline) m.positions.push_back({p.x, y, -p.y});
    for (std::size_t i = 0; i < ends.size(); i += 3) {
        m.indices.insert(m.indices.end(), {ends[i] + n, ends[i + 1] + n, ends[i + 2] + n});
        m.indices.insert(m.indices.end(), {ends[i], ends[i + 2], ends[i + 1]});
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t j = (i + 1) % n;
        m.indices.insert(m.indices.end(), {i, j, j + n, i, j + n, i + n});
    }
    return m;
}

void test_bevels() {
    std::printf("bevels\n");
    const double w = 0.05;
    const Mesh cube = bevel_mesh(make_box(), static_cast<float>(w));
    const Shape s = measure(cube);
    std::printf("  cube: %zu triangles, %zu vertices, area %.5f, volume %.6f\n", cube.indices.size() / 3, cube.positions.size(), s.area, s.volume);
    CHECK(cube.indices.size() / 3 == 44 && cube.positions.size() == 24 && s.sound && s.open == 0);
    const double edge = 1 - 2 * w, corner = std::sqrt(3.0) / 2 * w * w;
    CHECK(std::abs(s.area - (6 * edge * edge + 12 * edge * w * std::sqrt(2.0) + 8 * corner)) < 1e-5);
    CHECK(std::abs(s.volume - (1 - 12 * edge * w * w / 2 - 8 * (w * w * w * 5 / 6))) < 1e-5);

    // Nothing to do: no width, no hard edge, or edges that belong to one triangle only.
    CHECK(bevel_mesh(make_box(), 0.0f).indices == make_box().indices);
    const Mesh ball = make_sphere(3);
    CHECK(bevel_mesh(ball, 0.05f).positions.size() == ball.positions.size());
    CHECK(bevel_mesh(make_quad(), 0.05f).indices == make_quad().indices);
    CHECK(test::throws([] { bevel_mesh(make_box(), -1.0f); }) && test::throws([] { bevel_mesh(make_box(), NAN); }));
    CHECK(test::throws([] { bevel_mesh({{{0, 0, 0}}, {}, {0, 1, 2}}, 0.1f); }));

    // Inner corners, thin parts and round ones stay closed. A width without room for it is reduced where that is needed.
    const Mesh angle = prism({{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}, {0, 1, 2, 0, 2, 3, 0, 3, 5, 3, 4, 5});
    std::vector<Vec2> circle;
    std::vector<std::uint32_t> fan;
    for (std::uint32_t i = 0; i < 24; ++i) {
        circle.push_back({std::cos(static_cast<float>(i) * kPi / 12), std::sin(static_cast<float>(i) * kPi / 12)});
        if (i > 1) fan.insert(fan.end(), {0, i - 1, i});
    }
    const Mesh can = prism(circle, fan), sliver = prism({{0, 0}, {3, 0}, {3, 0.02f}, {0, 0.02f}}, {0, 1, 2, 0, 2, 3});
    for (const auto& [name, mesh] : {std::pair{"angle", angle}, {"can", can}, {"sliver", sliver}, {"wide", make_box()}}) {
        const float width = std::string(name) == "wide" ? 3.0f : 0.05f;
        const Mesh m = bevel_mesh(mesh, width);
        const Shape before = measure(bevel_mesh(mesh, 1e-5f)), after = measure(m);
        std::printf("  %-7s %3zu -> %3zu triangles, volume %.4f -> %.4f, %zu open sides\n", name, mesh.indices.size() / 3,
                    m.indices.size() / 3, before.volume, after.volume, after.open);
        CHECK(after.sound && after.open == 0 && m.indices.size() > mesh.indices.size());
        CHECK(after.volume > 0.2 * before.volume && after.volume < 1.01 * before.volume);
    }
    const Mesh rim = bevel_mesh(can, 0.05f);
    CHECK(rim.indices.size() / 3 == can.indices.size() / 3 + 2 * 24 * 2);  // two rims, and the side stays round

    // Vertices that faces share, with a mean of their normals: once the faces are apart, each of them is flat again.
    Mesh soft = make_box();
    for (Vec3 p : soft.positions) soft.normals.push_back(normalize(p));
    const Mesh flat = bevel_mesh(soft, 0.05f), hard = bevel_mesh(make_box(), 0.05f);
    const Shape shape = measure(flat);
    CHECK(flat.positions.size() == hard.positions.size() && shape.sound && shape.open == 0);
    for (Vec3 n : flat.normals) CHECK(std::max({std::abs(n.x), std::abs(n.y), std::abs(n.z)}) > 0.9999f);
    // The side of the can stays smooth around its axis, and the vertices of a smooth mesh keep what they have.
    Mesh smooth_can = can;
    for (Vec3 p : can.positions) smooth_can.normals.push_back(normalize(p - vec3(0, 0.5f, 0)));
    for (const Mesh side = bevel_mesh(smooth_can, 0.05f); const Vec3 n : side.normals)
        CHECK(std::abs(n.y) > 0.9999f || std::abs(n.y) < 1e-4f);

    // Textures go on: on the faces every point keeps its coordinates, on the strips they do not jump.
    const Mesh mapped = bevel_mesh(box_mapped(make_box(), {2, 1, 3}), 0.1f);
    CHECK(mapped.uvs.size() == mapped.positions.size() && mapped.indices.size() / 3 == 44);
    for (std::size_t i = 0; i < mapped.indices.size(); i += 3)
        for (std::size_t k = 0; k < 3; ++k) {
            const auto a = mapped.indices[i + k], b = mapped.indices[i + (k + 1) % 3];
            const Vec2 d = mapped.uvs[a] + mapped.uvs[b] * -1.0f;
            CHECK(std::sqrt(d.x * d.x + d.y * d.y) <= length(mapped.positions[a] - mapped.positions[b]) + 1e-4f);
        }
}

// A metal box in a dark room: none of its faces reflects the lamp towards the camera, only the edge between two can.
void test_highlights() {
    std::printf("edges in the light\n");
    const auto scene = [](float width) {
        Builder b;
        b.instance(b.mesh(bevel_mesh(make_box(), width)), b.material(make_material(vec3(0.9f), 0.25f, 1.0f)), rotation_y(0.6f));
        b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(15.0f))), translation({2.1f, 4.2f, -0.6f}) * rotation_x(kPi) * scaling(vec3(1.5f)));
        b.delta.set_environment(vec3(0.01f)).set_camera({{0, 1.0f, 4.0f}, {0, 0, 0}, {0, 1, 0}, 28.0f});
        return b.finish();
    };
    const auto brightest = [](const hal::RenderOutput& out) {
        std::vector<float> v;
        for (Vec3 c : out.linear) v.push_back(luminance(c));
        std::sort(v.begin(), v.end(), std::greater<>());
        return std::accumulate(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 100), 0.0) / static_cast<double>(v.size() / 100);
    };
    const auto bevelled = scene(0.03f);
    const auto out = render(*metal, bevelled.session.current(), settings(128, 64, 3));
    const double sharp = brightest(render(*metal, scene(0.0f).session.current(), settings(128, 64, 3))), round = brightest(out);
    std::printf("  brightest hundredth: %.3f sharp, %.3f bevelled\n", sharp, round);
    CHECK(round > 2 * sharp);
    const double parity = relative_l1(render(*metal, bevelled.session.current(), settings(64, 4, 3)),
                                      render(*cpu, bevelled.session.current(), settings(64, 4, 3)));
    std::printf("  parity %.2e\n", parity);
    CHECK(parity < 1e-3);
}

void test_scene_file(const std::filesystem::path& directory) {
    std::printf("scene file\n");
    png(directory, bytes_image(4, false, checker));
    const auto load = [&](const std::string& mesh) {
        const std::string path = (directory / "bevel.json").string();
        io::write_text(path, R"({"textures": {"arm": {"image": "image.png", "color_space": "linear"}},
            "materials": {"steel": {"roughness_tex": "arm", "metallic_tex": "arm", "metallic": 1}},
            "meshes": {"block": )" + mesh + R"(}, "instances": [{"mesh": "block", "material": "steel"}]})");
        return io::load_scene(path);
    };
    const Program p = load(R"({"primitive": "box", "size": [2, 0.1, 1], "bevel_width": 0.01})");
    const auto& state = *p.session.current().state;
    const Mesh& m = *state.meshes[0].value->data;
    CHECK(m.indices.size() / 3 == 44 && state.materials[0].value->metallic_tex == state.materials[0].value->roughness_tex);
    CHECK(!state.textures[0].value->data->unorm8.empty());
    float widest = 0;
    for (Vec3 v : m.positions) widest = std::max(widest, v.x);
    CHECK(widest == 1.0f);
    CHECK(load(R"({"primitive": "box"})").session.current().state->meshes[0].value->data->indices.size() == 36);
    for (const char* bad : {R"({"primitive": "box", "bevel_width": -1})", R"({"primitive": "box", "size": [0, 1, 1]})",
                            R"({"primitive": "sphere", "size": [1, 1, 1]})"})
        CHECK(test::throws([&] { load(bad); }));
}

}  // namespace

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    const auto directory = std::filesystem::temp_directory_path() / "sora_assets_mip_bevel";
    std::filesystem::create_directories(directory);
    test_formats();
    test_means();
    test_views_and_budget();
    test_footprints();
    test_parts();
    test_distance();
    test_fast_mode();
    test_gltf(directory);
    test_bevels();
    test_highlights();
    test_scene_file(directory);
    std::filesystem::remove_all(directory);
    return test::finish();
}
