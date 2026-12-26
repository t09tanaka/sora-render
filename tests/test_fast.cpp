// The fast mode on the GPU: unbiased before the filter, true to the energy after it, free of ghosts when
// the scene changes, repeatable, and without any influence on the reference mode.
#include <cstring>

#include "test_util.hpp"

using namespace sora;

namespace {

hal::RenderConfig settings(std::uint32_t width, std::uint32_t height, hal::RenderMode mode, std::uint32_t spp) {
    hal::RenderConfig c;
    c.width = width;
    c.height = height;
    c.mode = mode;
    c.spp = spp;
    return c;
}

// Renders `frames` frames of a still scene, as one sequence.
std::vector<hal::RenderOutput> sequence(hal::RenderBackend& backend, hal::RenderConfig config, int frames) {
    std::vector<hal::RenderOutput> outputs(static_cast<std::size_t>(frames));
    const std::uint32_t seed = config.seed;
    for (int k = 0; k < frames; ++k) {
        config.seed = seed + static_cast<std::uint32_t>(k);
        config.continues = k > 0;
        hal::RenderOutput& out = outputs[static_cast<std::size_t>(k)];
        backend.render(config, out);
        CHECK(out.stats.nan_count + out.stats.inf_count + out.stats.time_mismatch_count == 0);
        for (Vec3 c : out.linear) CHECK(c.x >= 0 && c.y >= 0 && c.z >= 0 && std::isfinite(c.x + c.y + c.z));
    }
    return outputs;
}

bool same_image(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    return a.linear.size() == b.linear.size() && a.rgba8 == b.rgba8 &&
           std::memcmp(a.linear.data(), b.linear.data(), a.linear.size() * sizeof(Vec3)) == 0;
}

// Only a glossy floor is in view, so every pixel shows one smooth piece of surface and its centre, all
// that the fast mode looks at, stands for the whole pixel. What surrounds the view adds a soft shadow,
// indirect light and three lights of unequal power, one of them large enough to be found by reflected
// rays as often as by light samples.
struct FloorScene {
    scene::SceneSession session;
    std::array<scene::Handle<scene::MaterialDesc>, 3> lights;

    FloorScene() {
        using namespace scene;
        SceneDelta delta;
        const auto quad = session.reserve_mesh();
        delta.set_mesh(quad, make_quad());
        const auto add = [&](const MaterialDesc& look, const Affine& place) {
            const auto material = session.reserve_material();
            delta.set_material(material, look);
            delta.set_instance(session.reserve_instance(), {quad, material, still(place)});
            return material;
        };
        const Affine down = rotation_x(kPi);
        add(make_material({0.6f, 0.6f, 0.5f}, 0.25f, 0.5f), scaling({8, 1, 8}));
        add(make_material({0.8f, 0.1f, 0.1f}, 1.0f, 0.0f, 0.0f),
            translation({-1.2f, 1, 0}) * rotation_y(kPi / 2) * rotation_x(kPi / 2) * scaling({2, 1, 2}));
        add(make_material(vec3(0.5f), 1.0f, 0.0f, 0.0f), translation({0.75f, 1, 0}) * scaling({0.3f, 1, 0.3f}));
        lights = {add(make_emitter(vec3(0)), translation({1.5f, 2, 0.1f}) * down * scaling({0.3f, 1, 0.3f})),
                  add(make_emitter(vec3(0)), translation({-0.3f, 2, -0.8f}) * down * scaling({1.0f, 1, 0.7f})),
                  add(make_emitter(vec3(0)), translation({0.2f, 2, 0.9f}) * down * scaling({0.2f, 1, 0.2f}))};
        delta.set_environment({0.05f, 0.06f, 0.08f});
        session.commit(delta);
    }
    // The camera flies along by a little more than a pixel per frame.
    scene::Snapshot at(int frame, std::array<float, 3> power) {
        const float x = 0.022f * static_cast<float>(frame);
        scene::SceneDelta delta;
        delta.set_camera({{x, 1.6f, 0}, {x, 0, 0}, {0, 0, -1}, 36.0f});
        const std::array<Vec3, 3> colors = {vec3(9, 8, 7), vec3(1, 2, 3), vec3(20, 15, 25)};
        for (std::size_t i = 0; i < 3; ++i) delta.set_material(lights[i], scene::make_emitter(colors[i] * power[i]));
        return session.commit(delta);
    }
};

// Without the filter every pixel is an unbiased estimate of its light, no matter what is reused from
// other pixels and frames, and even if the lights are no longer what they were in those frames.
void agrees_with_the_reference() {
    constexpr int kWidth = 96, kHeight = 54, kReplicates = 24;
    for (bool lights_change : {false, true}) {
        FloorScene floor;
        auto fast = hal::make_metal_backend(), pt = hal::make_metal_backend();
        const std::array<float, 3> before = {1, 1, 1},
                                   now = lights_change ? std::array<float, 3>{0.3f, 3, 0.8f} : before;
        const auto a = test::replicate(kReplicates, [&](int i) {
            auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, 4);
            config.denoise = false;
            hal::RenderOutput out;
            for (int k = 0; k < 4; ++k) {
                fast->upload_snapshot(floor.at(k, k < 3 ? before : now));
                config.seed = 1000 + 10 * static_cast<std::uint32_t>(i) + static_cast<std::uint32_t>(k);
                config.continues = k > 0;
                fast->render(config, out);
            }
            return test::to_image(out);
        });
        pt->upload_snapshot(floor.at(3, now));
        const auto b =
            test::replicate_backend(*pt, settings(kWidth, kHeight, hal::RenderMode::kPathTrace, 128), kReplicates, 1);
        test::compare(lights_change ? "floor, lights change in the last frame" : "floor", kWidth, kHeight, a, b);
    }
}

// The same for scenes with edges, moving things and many lights. Two runs of the fast mode are
// compared there, because it treats the edges in its own way.
void reuse_is_unbiased() {
    constexpr int kWidth = 96, kHeight = 54, kReplicates = 32;
    for (const char* scene : {"cornell", "multilight", "moving_shadow"}) {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(scene::make_builtin_scene(scene).session.current());
        const auto run = [&](bool restir) {
            return test::replicate(kReplicates, [&](int i) {
                auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, 8);
                config.denoise = false;
                config.restir = restir;
                config.seed = (restir ? 1000u : 9000u) + 10 * static_cast<std::uint32_t>(i);
                return test::to_image(sequence(*backend, config, restir ? 4 : 1).back());
            });
        };
        test::compare(std::string(scene) + ", reservoirs reused or not", kWidth, kHeight, run(true), run(false));
    }
}

// The filter may smooth, but light must neither appear nor vanish, overall or in any part of the image.
void filter_keeps_the_energy() {
    constexpr int kWidth = 320, kHeight = 180;
    for (const char* scene : {"furnace", "cornell", "multilight", "moving_shadow"}) {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(scene::make_builtin_scene(scene).session.current());
        hal::RenderOutput reference;
        backend->render(settings(kWidth, kHeight, hal::RenderMode::kPathTrace, 512), reference);
        const auto expected = test::to_image(reference);
        const auto frames = sequence(*backend, settings(kWidth, kHeight, hal::RenderMode::kFast, 2), 6);
        test::Image mean(expected.size(), 0.0);
        for (std::size_t k = 1; k < frames.size(); ++k) {
            const auto image = test::to_image(frames[k]);
            for (std::size_t i = 0; i < mean.size(); ++i) mean[i] += image[i] / static_cast<double>(frames.size() - 1);
            const double spp = static_cast<double>(frames[k].stats.samples) / (kWidth * kHeight);
            CHECK(spp >= 2 && spp <= 3.51);
        }
        const double level = test::region_mean(kWidth, 0, kWidth, 0, kHeight, 3)(expected);
        double worst = 0, worst_tile = 0;
        for (int c = 0; c < 3; ++c) {
            const auto whole = test::region_mean(kWidth, 0, kWidth, 0, kHeight, c);
            worst = std::max(worst, std::abs(whole(mean) - whole(expected)) / std::max(whole(expected), 0.1 * level));
            for (int ty = 0; ty < 6; ++ty)
                for (int tx = 0; tx < 8; ++tx) {
                    const auto tile = test::region_mean(kWidth, tx * 40, tx * 40 + 40, ty * 30, ty * 30 + 30, c);
                    worst_tile =
                        std::max(worst_tile, std::abs(tile(mean) - tile(expected)) / (tile(expected) + 0.1 * level));
                }
        }
        std::printf("%-14s energy after the filter: image %.3f%%  worst tile %.2f%%\n", scene, 100 * worst,
                    100 * worst_tile);
        CHECK(worst < 0.01);
        CHECK(worst_tile < 0.05);
    }
}

double tone(Vec3 c) { return std::log2(1.0 + 50.0 * luminance(c)); }

double squared_error(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.linear.size(); ++i) sum += std::pow(tone(a.linear[i]) - tone(b.linear[i]), 2);
    return sum / static_cast<double>(a.linear.size());
}

void filter_removes_noise() {
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(scene::make_builtin_scene("multilight").session.current());
    hal::RenderOutput reference;
    backend->render(settings(320, 180, hal::RenderMode::kPathTrace, 1024), reference);
    auto config = settings(320, 180, hal::RenderMode::kFast, 2);
    const double filtered = squared_error(sequence(*backend, config, 6).back(), reference);
    config.denoise = false;
    const double raw = squared_error(sequence(*backend, config, 6).back(), reference);
    std::printf("squared error at 2 spp: %.5f raw, %.5f filtered\n", raw, filtered);
    CHECK(filtered < raw / 10);
}

// Lights are seen at full strength and with sharp edges, whatever the filter does around them.
void lights_are_not_clamped() {
    for (const char* scene : {"cornell", "multilight"}) {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(scene::make_builtin_scene(scene).session.current());
        hal::RenderOutput reference;
        backend->render(settings(320, 180, hal::RenderMode::kPathTrace, 1024), reference);
        const auto image = sequence(*backend, settings(320, 180, hal::RenderMode::kFast, 2), 3).back();
        float brightest = 0;
        for (Vec3 c : reference.linear) brightest = std::max(brightest, max_component(c));
        CHECK(brightest > 5);
        int lit = 0;
        double worst = 0;
        for (std::size_t i = 0; i < image.linear.size(); ++i) {
            if (max_component(reference.linear[i]) < 0.5f * brightest) continue;
            ++lit;
            worst = std::max<double>(worst,
                                     std::abs(luminance(image.linear[i]) - luminance(reference.linear[i])) / brightest);
        }
        std::printf("%-14s %d bright pixels, worst error %.3f of the brightest\n", scene, lit, worst);
        CHECK(lit > 20);
        CHECK(worst < 0.2);
    }
}

// How much of the previous state is still in the image: 1 for a copy of it, 0 for the present one.
double stale_share(const hal::RenderOutput& image, const hal::RenderOutput& before, const hal::RenderOutput& now) {
    double along = 0, total = 0;
    for (std::size_t i = 0; i < now.linear.size(); ++i) {
        const double change = tone(before.linear[i]) - tone(now.linear[i]);
        along += (tone(image.linear[i]) - tone(now.linear[i])) * change;
        total += change * change;
    }
    return along / total;
}

scene::SceneDelta scale_lights(const scene::Snapshot& s, float factor, int every) {
    scene::SceneDelta delta;
    int n = 0;
    for (std::uint32_t i = 0; i < s.state->materials.size(); ++i) {
        const auto& slot = s.state->materials[i];
        if (!slot.value || is_black(slot.value->emission) || n++ % every != 0) continue;
        auto material = *slot.value;
        material.emission = material.emission * factor;
        delta.set_material({i, slot.generation}, material);
    }
    return delta;
}

void no_ghosts() {
    constexpr std::uint32_t kWidth = 320, kHeight = 180;
    const auto fast_config = settings(kWidth, kHeight, hal::RenderMode::kFast, 2);
    auto pt_config = settings(kWidth, kHeight, hal::RenderMode::kPathTrace, 256);
    pt_config.seed = 900;

    struct Event {
        const char* name;
        std::function<scene::SceneDelta(const scene::Snapshot&)> change;
        double at_once, later;  // largest stale share in the frame of the event and three frames later
    };
    const Event events[] = {
        {"every light dims by 30%", [](const auto& s) { return scale_lights(s, 0.7f, 1); }, 0.1, 0.05},
        {"every other light goes out", [](const auto& s) { return scale_lights(s, 0.0f, 2); }, 0.08, 0.05},
        {"the camera jumps", [](const scene::Snapshot& s) {
             auto camera = s.state->camera;
             camera.position.x += 4;
             return scene::SceneDelta().set_camera(camera);
         }, 0.05, 0.05},
    };
    for (const Event& event : events) {
        auto fast = hal::make_metal_backend(), pt = hal::make_metal_backend();
        auto program = scene::make_builtin_scene("multilight");
        hal::RenderOutput before, now, image;
        pt->upload_snapshot(program.session.current());
        fast->upload_snapshot(program.session.current());
        pt->render(pt_config, before);
        sequence(*fast, fast_config, 5);
        const auto changed = program.session.commit(event.change(program.session.current()));
        pt->upload_snapshot(changed);
        fast->upload_snapshot(changed);
        pt->render(pt_config, now);
        double shares[4];
        for (std::uint32_t k = 0; k < 4; ++k) {
            auto config = fast_config;
            config.seed = 6 + k;
            config.continues = true;
            fast->render(config, image);
            shares[k] = stale_share(image, before, now);
        }
        std::printf("%-27s stale share %.3f %.3f %.3f %.3f\n", event.name, shares[0], shares[1], shares[2], shares[3]);
        CHECK(std::abs(shares[0]) < event.at_once);
        CHECK(std::abs(shares[3]) < event.later);
    }

    // A shadow that slides on over a still floor: compared with one frame earlier, all the time.
    auto fast = hal::make_metal_backend(), pt = hal::make_metal_backend();
    auto program = scene::make_builtin_scene("moving_shadow");
    hal::RenderOutput before, now, image;
    double worst = 0;
    for (int k = 0; k < 8; ++k) {
        const auto snapshot = program.session.commit(program.evaluate(0.02f * static_cast<float>(k)));
        fast->upload_snapshot(snapshot);
        auto config = fast_config;
        config.seed = 1 + static_cast<std::uint32_t>(k);
        config.continues = k > 0;
        fast->render(config, image);
        CHECK(image.stats.time_mismatch_count == 0);
        if (k < 3) continue;
        pt->upload_snapshot(snapshot);
        std::swap(before, now);
        pt->render(pt_config, now);
        if (k > 3) worst = std::max(worst, stale_share(image, before, now));
    }
    std::printf("a shadow slides             lags by at most %.3f frames\n", worst);
    CHECK(worst < 0.3);
}

void repeatable() {
    const auto snapshot = scene::make_builtin_scene("multilight").session.current();
    const auto config = settings(200, 113, hal::RenderMode::kFast, 2);
    auto first = hal::make_metal_backend(), second = hal::make_metal_backend();
    first->upload_snapshot(snapshot);
    second->upload_snapshot(snapshot);

    const auto pt = settings(200, 113, hal::RenderMode::kPathTrace, 4);
    hal::RenderOutput pt_before, pt_after;
    first->render(pt, pt_before);
    const auto a = sequence(*first, config, 4), b = sequence(*second, config, 4), again = sequence(*first, config, 4);
    first->render(pt, pt_after);
    for (std::size_t k = 0; k < a.size(); ++k) {
        CHECK(same_image(a[k], b[k]));      // depends on nothing but its input
        CHECK(same_image(a[k], again[k]));  // and a new sequence remembers nothing of the old one
    }
    CHECK(!same_image(a[1], a[2]));
    CHECK(same_image(pt_before, pt_after));  // the reference mode does not notice any of this
}

// Reuse refers to the frame rendered last, not to the state uploaded last.
void uploads_do_not_matter() {
    const auto config = settings(200, 113, hal::RenderMode::kFast, 2);
    const auto render = [&](const std::vector<std::vector<float>>& uploads) {
        auto backend = hal::make_metal_backend();
        auto program = scene::make_builtin_scene("moving_shadow");
        std::vector<hal::RenderOutput> frames(uploads.size());
        for (std::size_t k = 0; k < uploads.size(); ++k) {
            for (float t : uploads[k]) backend->upload_snapshot(program.session.commit(program.evaluate(t)));
            auto c = config;
            c.seed = 1 + static_cast<std::uint32_t>(k);
            c.continues = k > 0;
            backend->render(c, frames[k]);
        }
        return frames;
    };
    const auto plain = render({{0.0f}, {0.02f}, {0.02f}, {0.04f}});
    const auto others = render({{0.0f}, {0.3f, 0.02f}, {}, {0.04f, 0.04f}});
    for (std::size_t k = 0; k < plain.size(); ++k) CHECK(same_image(plain[k], others[k]));

    // And the previous frame really is of use: the second frame needs far fewer samples than the first.
    CHECK(plain[1].stats.samples * 5 < plain[0].stats.samples);
}

// Odd sizes, odd and large sample counts, no bounces, other resolutions on the way.
void unusual_settings() {
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(scene::make_builtin_scene("cornell").session.current());
    sequence(*backend, settings(200, 1, hal::RenderMode::kFast, 2), 3);  // too coarse to judge,
    sequence(*backend, settings(1, 200, hal::RenderMode::kFast, 5), 3);  // but it has to survive them
    struct Case {
        std::uint32_t width, height, spp, bounces;
    };
    for (const Case& c : {Case{61, 37, 3, 8}, Case{61, 37, 65, 0}, Case{128, 72, 7, 8}, Case{128, 72, 2, 1}}) {
        auto config = settings(c.width, c.height, hal::RenderMode::kFast, c.spp);
        config.max_bounces = c.bounces;
        const auto frames = sequence(*backend, config, 3);
        config.mode = hal::RenderMode::kPathTrace;
        config.spp = 2048;
        hal::RenderOutput reference;
        backend->render(config, reference);
        const double ratio = frames.back().stats.mean_luminance / reference.stats.mean_luminance;
        std::printf("%3u x %-3u %2u spp %u bounces: brightness %.4f of the reference\n", c.width, c.height, c.spp,
                    c.bounces, ratio);
        CHECK(std::abs(ratio - 1) < 0.02);
    }
    CHECK(test::throws([&] {
        hal::RenderOutput out;
        backend->render(settings(64, 64, hal::RenderMode::kFast, 1), out);
    }));
    CHECK(test::throws([] {
        auto cpu = hal::make_cpu_backend();
        cpu->upload_snapshot(scene::make_builtin_scene("furnace").session.current());
        hal::RenderOutput out;
        cpu->render(settings(16, 16, hal::RenderMode::kFast, 2), out);
    }));
}

}  // namespace

int main() {
    agrees_with_the_reference();
    reuse_is_unbiased();
    filter_keeps_the_energy();
    filter_removes_noise();
    lights_are_not_clamped();
    no_ghosts();
    repeatable();
    uploads_do_not_matter();
    unusual_settings();
    return test::finish();
}
