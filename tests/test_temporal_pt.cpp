// Reuse of the frames before by the path tracing mode: no ghosts where things have moved, no lag of shadows, no drift where
// nothing moves, less noise in what stays, and nothing at all for those who have not asked for it.
#include "test_util.hpp"

#include <memory>
#include <numeric>

#include "core/scene_builder.hpp"
#include "hal/denoise.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

constexpr std::uint32_t kSize = 96;
constexpr float kStep = 0.45f;  // by which things move in a frame

std::unique_ptr<hal::RenderBackend> metal, cpu;

hal::RenderConfig settings(std::uint32_t spp, bool temporal) {
    hal::RenderConfig c;
    c.width = c.height = kSize;
    c.spp = spp;
    c.max_bounces = 3;
    c.texture_filter_spp = 16;
    c.temporal = temporal;
    return c;
}

Camera camera_at_x(float x) { return {{x, 1.2f, 5.0f}, {x, 0.8f, 0.0f}, {0, 1, 0}, 40.0f}; }

struct World {
    Program program;
    Handle<Instance> box, roof;
};
enum Lighting { kSoftLamp, kSunlight, kSparkles };

// A checkered floor and a wall, a red box in front of them, and something above, out of sight, that throws a shadow.
World make_world(Lighting lighting) {
    Builder b;
    TextureDesc checks{8, 8, {}, {}};
    for (int i = 0; i < 64; ++i) {
        const float v = (i + i / 8) % 2 == 0 ? 0.8f : 0.3f;
        checks.linear.insert(checks.linear.end(), {v, v, v, 1.0f});
    }
    MaterialDesc floor = make_material(vec3(1.0f), 0.9f);
    floor.base_color_tex = b.texture(checks);
    b.instance(b.mesh(make_quad()), b.material(floor), scaling(vec3(8.0f)));
    b.instance(b.mesh(make_quad()), b.material(make_material(vec3(0.7f), 0.9f)),
               translation({0, 0, -2.0f}) * rotation_x(0.5f * kPi) * scaling(vec3(12.0f)));
    const auto cube = b.mesh(make_box());
    World w;
    w.box = b.instance(cube, b.material(make_material({0.9f, 0.05f, 0.05f}, 0.9f)), translation({-1.4f, 0.5f, 0.0f}));
    w.roof = b.instance(cube, b.material(make_material(vec3(0.5f), 0.9f)), translation({-20.0f, 4.0f, 0.0f}));
    if (lighting == kSunlight) {
        b.delta.set_sun({.direction = {0.0f, 1.0f, 0.05f}, .angular_diameter_deg = 0.53f, .radiance = vec3(6e4f)});
    } else {
        const float size = lighting == kSparkles ? 0.5f : 1.5f;
        const Affine place = translation({0.5f, 3.5f, 1.0f});
        b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(lighting == kSparkles ? 100.0f : 10.0f))),
                   place * rotation_x(kPi) * scaling(vec3(size)));
        // Behind glass no light sample finds it, only one scattered ray in hundreds: very bright dots.
        if (lighting == kSparkles) b.instance(cube, b.material(make_glass(1.01f)), place * scaling(vec3(0.7f)));
    }
    b.delta.set_environment(vec3(0.15f));
    b.delta.set_camera(camera_at_x(0.0f));
    w.program = b.finish();
    return w;
}

using Frames = std::vector<hal::RenderOutput>;

// `edit` tells what changes at frame k. Seeds go on from frame to frame, as in the command line tool.
Frames render(hal::RenderBackend& backend, SceneSession session, const hal::RenderConfig& config, std::uint32_t count,
              const std::function<SceneDelta(std::uint32_t)>& edit, std::uint32_t steps = 1, std::uint32_t cut_at = 0) {
    Frames frames;
    for (std::uint32_t k = 0; k < count; ++k) {
        hal::RenderConfig c = config;
        c.seed = config.seed + k;
        c.continues = k != 0 && k != cut_at;
        hal::RenderOutput out;
        hal::render_in_steps(backend, session, c, steps, [&](float from, float) { return from == 0.0f ? edit(k) : SceneDelta{}; }, out);
        CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0);
        for (Vec3 v : out.linear) CHECK(v.x >= 0.0f && v.y >= 0.0f && v.z >= 0.0f);
        frames.push_back(std::move(out));
    }
    return frames;
}

const auto kNothing = [](std::uint32_t) { return SceneDelta{}; };

// Slots of the instances that the camera sees.
std::vector<std::uint32_t> seen(hal::RenderBackend& backend, SceneSession session, const SceneDelta& delta) {
    const Snapshot snapshot = session.commit(delta);
    backend.upload_snapshot(snapshot);
    const auto list = build_draw_list(*snapshot.state).instances;
    std::vector<std::uint32_t> slots;
    for (const HitItem& h : backend.seen_surfaces(settings(1, true), 0.5f))
        slots.push_back(h.instance == kNoHit ? kNoHit : list[h.instance].slot);
    return slots;
}

double squared_error(const hal::RenderOutput& a, const hal::RenderOutput& truth) {
    double sum = 0.0;
    for (std::size_t i = 0; i < truth.linear.size(); ++i) {
        const Vec3 d = a.linear[i] - truth.linear[i];
        sum += dot(d, d) / (dot(truth.linear[i], truth.linear[i]) + 1e-2);
    }
    return sum / static_cast<double>(truth.linear.size());
}

double mean_over(const hal::RenderOutput& out, const std::vector<std::uint32_t>& pixels) {
    double sum = 0.0;
    for (std::uint32_t i : pixels) sum += luminance(out.linear[i]);
    return sum / static_cast<double>(pixels.size());
}

// The background that a fast box has just uncovered shows nothing but its own samples, to the bit.
void no_ghost_behind_a_moving_box(hal::RenderBackend& backend) {
    World w = make_world(kSoftLamp);
    const auto move = [&](std::uint32_t k) {
        SceneDelta d;
        return d.set_transform(w.box, still(translation({-1.4f + kStep * static_cast<float>(k), 0.5f, 0.0f})));
    };
    const Frames plain = render(backend, w.program.session, settings(4, false), 6, move);
    const Frames reused = render(backend, w.program.session, settings(4, true), 6, move);
    std::size_t uncovered = 0, kept = 0;
    for (std::uint32_t k = 1; k < 6; ++k) {
        const auto before = seen(backend, w.program.session, move(k - 1)), now = seen(backend, w.program.session, move(k));
        for (std::size_t i = 0; i < now.size(); ++i) {
            if (now[i] == before[i]) {
                kept += reused[k].linear[i] == plain[k].linear[i] ? 0 : 1;
                continue;
            }
            if (before[i] != w.box.index) continue;
            ++uncovered;
            CHECK(reused[k].linear[i] == plain[k].linear[i]);
        }
    }
    std::printf("  %s: %zu uncovered pixels, %zu that reuse\n", backend.name(), uncovered, kept);
    CHECK(uncovered > 200 && kept > 10000);
}

// Light that has changed on surfaces that have not: the shadow of something above the picture runs over the floor.
void shadows_do_not_lag(hal::RenderBackend& backend) {
    World w = make_world(kSunlight);
    const auto move = [&](std::uint32_t k) {
        SceneDelta d;
        return d.set_transform(w.roof, still(translation({-1.5f + 0.6f * static_cast<float>(k), 4.0f, 1.0f}) * scaling(vec3(1.0f, 0.1f, 1.0f))));
    };
    const Frames truth = render(backend, w.program.session, settings(256, false), 5, move);
    const Frames reused = render(backend, w.program.session, settings(8, true), 5, move);
    for (std::uint32_t k = 1; k < 5; ++k) {
        std::vector<std::uint32_t> lit, darkened;
        for (std::uint32_t i = 0; i < kSize * kSize; ++i) {
            const float now = luminance(truth[k].linear[i]), before = luminance(truth[k - 1].linear[i]);
            if (now > 2.0f * before) lit.push_back(i);
            if (now < 0.5f * before) darkened.push_back(i);
        }
        CHECK(lit.size() > 50 && darkened.size() > 50);
        for (const auto& region : {lit, darkened}) {
            const double now = mean_over(truth[k], region), before = mean_over(truth[k - 1], region);
            const double lag = (mean_over(reused[k], region) - now) / (before - now);
            std::printf("  %s: frame %u, %zu pixels, %+.4f of the change is missing\n", backend.name(), k, region.size(), lag);
            CHECK(std::abs(lag) < 0.03);
        }
    }
}

// A camera that moves by a part of a pixel, or by several, and one that cuts to another view.
void the_camera_moves(hal::RenderBackend& backend) {
    const World w = make_world(kSoftLamp);
    for (const float speed : {0.012f, 0.15f}) {
        const auto pan = [&](std::uint32_t k) {
            SceneDelta d;
            return d.set_camera(camera_at_x((k >= 5 ? 3.0f : 0.0f) + speed * static_cast<float>(k)));
        };
        const Frames truth = render(backend, w.program.session, settings(256, false), 5, pan);
        const Frames plain = render(backend, w.program.session, settings(4, false), 7, pan);
        const Frames reused = render(backend, w.program.session, settings(4, true), 7, pan, 1, 5);
        const double before = squared_error(plain[4], truth[4]), after = squared_error(reused[4], truth[4]);
        std::printf("  %s: camera at %.3f a frame, error %.5f, with reuse %.5f\n", backend.name(), speed, before, after);
        CHECK(after < 0.7 * before);
        CHECK(reused[0].linear == plain[0].linear && reused[5].linear == plain[5].linear);  // nothing to reuse
        CHECK(!(reused[6].linear == plain[6].linear));
    }
}

// What a mirror shows does not move along with it, whether the eye moves or the mirror turns where it stands. That it is one
// may also be written in a texture.
void mirrors_do_not_smear(hal::RenderBackend& backend) {
    for (const bool textured : {false, true}) {
        Builder b;
        MaterialDesc polished = make_material(vec3(0.9f), textured ? 1.0f : 0.1f, 1.0f);
        if (textured) polished.roughness_tex = b.texture(compact({1, 1, {0.0f, 0.2f, 0.0f, 1.0f}, {}}));
        const auto upright = [](float turn) { return still(translation({0, 0.8f, 0}) * rotation_y(turn) * rotation_x(0.5f * kPi) * scaling(vec3(4.0f))); };
        const auto mirror = b.instance(b.mesh(make_quad()), b.material(polished), upright(0.0f).open);
        b.instance(b.mesh(make_box()), b.material(make_material({0.9f, 0.05f, 0.05f}, 0.9f)), translation({0.8f, 0.8f, 7.0f}));
        b.delta.set_environment(vec3(0.5f));
        b.delta.set_camera(camera_at_x(0.0f));
        const Program program = b.finish();
        const std::function<SceneDelta(std::uint32_t)> cases[] = {
            kNothing,
            [&](std::uint32_t k) { SceneDelta d; return d.set_camera(camera_at_x(0.1f * static_cast<float>(k))); },
            [&](std::uint32_t k) { SceneDelta d; return d.set_transform(mirror, upright(0.0002f + 0.0005f * static_cast<float>(k))); }};
        for (int i = 0; i < 3; ++i) {
            hal::RenderConfig c = settings(1, false);
            c.width = c.height = 4 * kSize;  // so many that half a thousandth of a radian is seen, which is less than a packed normal tells
            const Frames plain = render(backend, program.session, c, 3, cases[i]);
            c.temporal = true;
            const Frames reused = render(backend, program.session, c, 3, cases[i]);
            CHECK((reused[2].linear == plain[2].linear) == (i != 0));
        }
    }
}

// Only the part of a surface counts as a mirror that its texture makes one. Colours tell which that is.
void a_texture_is_read_the_right_way_up(hal::RenderBackend& backend) {
    Builder b;
    TextureDesc roughness{1, 64, {}, {}}, color{1, 64, {}, {}};
    for (int row = 0; row < 64; ++row) {
        const float dry = row < 32 ? 1.0f : 0.0f;
        roughness.linear.insert(roughness.linear.end(), {0.0f, 0.2f + 0.7f * dry, 0.0f, 1.0f});
        color.linear.insert(color.linear.end(), {0.8f * dry, 0.0f, 0.8f - 0.8f * dry, 1.0f});
    }
    MaterialDesc m = make_material(vec3(1.0f), 1.0f);
    m.roughness_tex = b.texture(roughness);
    m.base_color_tex = b.texture(color);
    Mesh wall = make_quad();
    for (Vec3 p : wall.positions) wall.uvs.push_back({0.5f + p.x, 0.5f + p.z});
    b.instance(b.mesh(wall), b.material(m), translation({0, 0.8f, 0}) * rotation_x(0.5f * kPi) * scaling(vec3(4.0f)));
    b.instance(b.mesh(make_box()), b.material(make_emitter(vec3(3.0f))), translation({0.8f, 0.8f, 7.0f}));
    b.delta.set_environment(vec3(0.5f));
    b.delta.set_camera(camera_at_x(0.0f));
    const Program program = b.finish();
    const auto pan = [](std::uint32_t k) { SceneDelta d; return d.set_camera(camera_at_x(0.1f * static_cast<float>(k))); };
    hal::RenderConfig c = settings(4, false);
    c.aov = true;
    const Frames plain = render(backend, program.session, c, 3, pan);
    c.temporal = true;
    const Frames reused = render(backend, program.session, c, 3, pan);
    std::size_t dry = 0, wet = 0, dry_reused = 0, wet_reused = 0;
    for (std::size_t i = 0; i < plain[2].linear.size(); ++i) {
        const Vec3 a = plain[2].albedo[i];
        const bool same = plain[2].linear[i] == reused[2].linear[i];
        if (a.x > 2.0f * a.z) ++dry, dry_reused += !same;
        if (a.z > 2.0f * a.x) ++wet, wet_reused += !same;
    }
    std::printf("  %s: reused by %zu of %zu rough pixels, and %zu of %zu smooth ones\n", backend.name(), dry_reused, dry, wet_reused, wet);
    CHECK(dry > 2000 && wet > 2000 && dry_reused > dry / 2 && wet_reused <= kSize);  // but for the row between the two
}

// Clamps that treat dark and bright noise differently darken an image a little in every frame.
void no_drift(hal::RenderBackend& backend) {
    for (const Lighting lighting : {kSoftLamp, kSparkles}) {
        const World w = make_world(lighting);
        hal::RenderConfig much = settings(1024, false);
        much.seed = 1000;
        const auto truth = std::move(render(backend, w.program.session, much, 1, kNothing)[0]);
        constexpr std::uint32_t kFrames = 48;
        const Frames plain = render(backend, w.program.session, settings(4, false), kFrames, kNothing);
        const Frames reused = render(backend, w.program.session, settings(4, true), kFrames, kNothing);
        std::vector<std::uint32_t> all(kSize * kSize);
        std::iota(all.begin(), all.end(), 0u);
        const double level = mean_over(truth, all);
        double early = 0.0, late = 0.0, unfiltered = 0.0, error = 0.0, noise = 0.0;
        for (std::uint32_t k = 16; k < kFrames; ++k) {
            (k < 32 ? early : late) += mean_over(reused[k], all) / level / 16.0 - 1.0 / 16.0;
            unfiltered += mean_over(plain[k], all) / level / 32.0 - 1.0 / 32.0;
            error += squared_error(reused[k], truth) / 32.0;
            noise += squared_error(plain[k], truth) / 32.0;
        }
        std::printf("  %s: %s, brightness %+.4f and %+.4f, without reuse %+.4f; error %.5f, without reuse %.5f\n", backend.name(),
                    lighting == kSparkles ? "sparkles" : "soft light", early, late, unfiltered, error, noise);
        // Rare bright paths make the mean itself noisy, by 0.02 or so, and the few that are taken for a change are lost.
        const double tolerance = lighting == kSparkles ? 0.1 : 0.01;
        CHECK(std::abs(early - unfiltered) < tolerance && std::abs(late - unfiltered) < tolerance);
        CHECK(std::abs(late - early) < tolerance);
        CHECK(error < 0.4 * noise);
    }
}

// Things that turn take their texture along, and the parts of a shutter interval make one frame.
void one_frame_of_several_parts(hal::RenderBackend& backend) {
    World w = make_world(kSoftLamp);
    const auto turn = [&](std::uint32_t k) {
        const auto pose = [](float t) { return translation({-0.3f, 0.5f, 0.0f}) * rotation_y(0.04f * t); };
        SceneDelta d;
        return d.set_transform(w.box, {pose(static_cast<float>(k)), pose(static_cast<float>(k) + 0.5f)});
    };
    const Frames truth = render(backend, w.program.session, settings(256, false), 5, turn, 2);
    const Frames plain = render(backend, w.program.session, settings(4, false), 5, turn, 2);
    const Frames reused = render(backend, w.program.session, settings(4, true), 5, turn, 2);
    const double before = squared_error(plain[4], truth[4]), after = squared_error(reused[4], truth[4]);
    std::printf("  %s: two parts, error %.5f, with reuse %.5f\n", backend.name(), before, after);
    CHECK(reused[0].linear == plain[0].linear);
    CHECK(after < 0.6 * before);
}

void with_adaptive_sampling(hal::RenderBackend& backend) {
    const World w = make_world(kSoftLamp);
    hal::RenderConfig much = settings(1024, false);
    much.seed = 1000;
    const auto truth = std::move(render(backend, w.program.session, much, 1, kNothing)[0]);
    hal::RenderConfig c = settings(16, false);
    c.adaptive = true;
    c.adaptive_threshold = 0.035f;
    const Frames plain = render(backend, w.program.session, c, 8, kNothing);
    c.temporal = true;
    const Frames reused = render(backend, w.program.session, c, 8, kNothing);
    CHECK(reused[7].stats.samples == plain[7].stats.samples);
    CHECK(reused[7].stats.samples < std::uint64_t{16} * kSize * kSize);
    const double before = squared_error(plain[7], truth), after = squared_error(reused[7], truth);
    std::printf("  %s: adaptive, error %.5f, with reuse %.5f\n", backend.name(), before, after);
    CHECK(after < 0.5 * before);
}

// What happens to an image after it was handed out is nobody's history.
void the_history_is_private(hal::RenderBackend& backend) {
    const World w = make_world(kSoftLamp);
    const Frames expected = render(backend, w.program.session, settings(4, true), 3, kNothing);
    SceneSession session = w.program.session;
    hal::RenderOutput out;
    for (std::uint32_t k = 0; k < 3; ++k) {
        hal::RenderConfig c = settings(4, true);
        c.seed += k;
        c.continues = k > 0;
        c.aov = k == 1;  // asking for more images does not change this one
        hal::render_in_steps(backend, session, c, 1, [](float, float) { return SceneDelta{}; }, out);
        CHECK(out.linear == expected[k].linear);
        CHECK(out.albedo.size() == (c.aov ? out.linear.size() : 0) && out.normal.size() == out.albedo.size());
        out.linear.assign(out.linear.size(), vec3(1e6f));
        if (c.aov) out.albedo.assign(out.albedo.size(), vec3(-7.0f)), out.normal.assign(out.normal.size(), vec3(9.0f));
    }
    // Another size starts anew.
    hal::RenderConfig small = settings(4, true);
    small.width = 40;
    small.continues = true;
    hal::render_in_steps(backend, session, small, 1, [](float, float) { return SceneDelta{}; }, out);
    small.temporal = false;
    hal::RenderOutput plain;
    hal::render_in_steps(backend, session, small, 1, [](float, float) { return SceneDelta{}; }, plain);
    CHECK(out.linear == plain.linear);
}

// Nobody else notices that it exists: not a frame without it in between, nor the fast mode.
void off_means_off(hal::RenderBackend& backend) {
    const World w = make_world(kSoftLamp);
    auto fresh = hal::make_backend(backend.name());
    const Frames expected = render(*fresh, w.program.session, settings(4, false), 2, kNothing);
    render(backend, w.program.session, settings(4, true), 2, kNothing);
    const Frames after = render(backend, w.program.session, settings(4, false), 2, kNothing);
    for (int k = 0; k < 2; ++k)
        CHECK(after[k].linear == expected[k].linear && after[k].rgba8 == expected[k].rgba8 && after[k].albedo.empty());

    hal::RenderConfig c = settings(4, true);
    c.mode = hal::RenderMode::kFast;
    CHECK(test::throws([&] { hal::validate(c); }));
}

void memory() {
    const World w = make_world(kSoftLamp);
    const SceneState& state = *w.program.session.current().state;
    hal::RenderConfig c = settings(8, false);
    c.width = 1080;
    c.height = 1920;
    c.aov = true;
    const auto without = *metal->estimate_memory(c, state, {});
    c.temporal = true;
    const auto with = *metal->estimate_memory(c, state, {});
    const std::uint64_t pixels = std::uint64_t{c.width} * c.height;
    const double per_pixel = static_cast<double>(with.total() - without.total()) / static_cast<double>(pixels);
    std::printf("  %.0f bytes per pixel, %.0f MiB of 1080 x 1920 in all\n", per_pixel, static_cast<double>(with.total()) / 1048576.0);
    CHECK(with.framebuffers - without.framebuffers >= pixels * sizeof(HitItem) + hal::TemporalHistory::bytes(pixels));
    CHECK(per_pixel < 160.0);
    CHECK(with.total() < std::uint64_t{1024} << 20);
}

// The same images by either backend. What they gather goes back into the next frame, so errors would add up.
void parity() {
    World w = make_world(kSoftLamp);
    const auto move = [&](std::uint32_t k) {
        const float t = static_cast<float>(k);
        SceneDelta d;
        d.set_camera(camera_at_x(0.02f * t));
        return d.set_transform(w.box, still(translation({-0.9f + 0.1f * t, 0.5f, 0.0f}) * rotation_y(0.1f * t)));
    };
    const Frames a = render(*metal, w.program.session, settings(8, true), 6, move);
    const Frames b = render(*cpu, w.program.session, settings(8, true), 6, move);
    for (std::uint32_t k = 0; k < 6; ++k) {
        std::size_t different = 0;
        double sum = 0.0, total = 0.0;
        for (std::size_t i = 0; i < a[k].linear.size(); ++i) {
            const Vec3 d = a[k].linear[i] - b[k].linear[i];
            const float level = luminance(b[k].linear[i]);
            sum += length(d);
            total += level;
            different += length(d) > 0.02f * level + 1e-4f;
        }
        std::printf("  frame %u: %.2e of the light, %zu pixels differ\n", k, sum / total, different);
        CHECK(sum / total < 2e-3 && different < a[k].linear.size() / 100);
    }
}

}  // namespace

int main() {
    metal = hal::make_metal_backend();
    cpu = hal::make_cpu_backend();
    for (hal::RenderBackend* backend : {metal.get(), cpu.get()}) {
        no_ghost_behind_a_moving_box(*backend);
        the_history_is_private(*backend);
        mirrors_do_not_smear(*backend);
        a_texture_is_read_the_right_way_up(*backend);
        off_means_off(*backend);
    }
    shadows_do_not_lag(*metal);
    the_camera_moves(*metal);
    no_drift(*metal);
    one_frame_of_several_parts(*metal);
    with_adaptive_sampling(*metal);
    memory();
    parity();
    return test::finish();
}
