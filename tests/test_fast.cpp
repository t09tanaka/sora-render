// The fast mode on the GPU: unbiased before the filter, true to the energy after it, free of ghosts when
// the scene changes, repeatable, and without any influence on the reference mode.
#include <cstring>
#include <numeric>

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
// other pixels and frames, and even if the lights are no longer what they were in those frames. With one
// sample per frame, reservoirs of the chain that has its turn come from two frames ago at the same pixel but
// from the last one next to it.
void agrees_with_the_reference() {
    constexpr int kWidth = 96, kHeight = 54, kReplicates = 24;
    for (bool lights_change : {false, true}) {
        FloorScene floor;
        auto fast = hal::make_metal_backend(), pt = hal::make_metal_backend();
        const std::array<float, 3> before = {1, 1, 1},
                                   now = lights_change ? std::array<float, 3>{0.3f, 3, 0.8f} : before;
        pt->upload_snapshot(floor.at(3, now));
        const auto expected =
            test::replicate_backend(*pt, settings(kWidth, kHeight, hal::RenderMode::kPathTrace, 128), kReplicates, 1);
        for (std::uint32_t spp : {1u, 4u}) {
            const auto image = test::replicate(kReplicates * 4 / static_cast<int>(spp), [&](int i) {
                auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, spp);
                config.denoise = false;
                hal::RenderOutput out;
                for (int k = 0; k < 4; ++k) {
                    fast->upload_snapshot(floor.at(k, k < 3 ? before : now));
                    config.seed = 1000 + 10 * static_cast<std::uint32_t>(i) + static_cast<std::uint32_t>(k);
                    config.continues = k > 0;
                    fast->render(config, out);
                }
                CHECK(out.stats.samples == std::uint64_t{kWidth} * kHeight * spp);
                return test::to_image(out);
            });
            test::compare("floor, " + std::to_string(spp) + " spp" +
                              (lights_change ? ", lights change in the last frame" : ""),
                          kWidth, kHeight, image, expected);
        }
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
        for (std::uint32_t spp : {1u, 2u}) {
            const auto frames = sequence(*backend, settings(kWidth, kHeight, hal::RenderMode::kFast, spp), 6);
            test::Image mean(expected.size(), 0.0);
            for (std::size_t k = 1; k < frames.size(); ++k) {
                const auto image = test::to_image(frames[k]);
                for (std::size_t i = 0; i < mean.size(); ++i)
                    mean[i] += image[i] / static_cast<double>(frames.size() - 1);
                const double taken = static_cast<double>(frames[k].stats.samples) / (kWidth * kHeight);
                CHECK(taken >= spp && taken <= spp + 0.51);
            }
            const double level = test::region_mean(kWidth, 0, kWidth, 0, kHeight, 3)(expected);
            double worst = 0, worst_tile = 0;
            for (int c = 0; c < 3; ++c) {
                const auto whole = test::region_mean(kWidth, 0, kWidth, 0, kHeight, c);
                const double least = std::max(whole(expected), 0.1 * level);
                worst = std::max(worst, std::abs(whole(mean) - whole(expected)) / least);
                for (int ty = 0; ty < 6; ++ty)
                    for (int tx = 0; tx < 8; ++tx) {
                        const auto tile = test::region_mean(kWidth, tx * 40, tx * 40 + 40, ty * 30, ty * 30 + 30, c);
                        const double error = std::abs(tile(mean) - tile(expected));
                        worst_tile = std::max(worst_tile, error / (tile(expected) + 0.1 * level));
                    }
            }
            std::printf("%-14s energy after the filter at %u spp: image %.3f%%  worst tile %.2f%%\n", scene, spp,
                        100 * worst, 100 * worst_tile);
            CHECK(worst < 0.01);
            CHECK(worst_tile < 0.05);
        }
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
    for (std::uint32_t spp : {1u, 2u}) {
        auto config = settings(320, 180, hal::RenderMode::kFast, spp);
        const double filtered = squared_error(sequence(*backend, config, 6).back(), reference);
        config.denoise = false;
        const double raw = squared_error(sequence(*backend, config, 6).back(), reference);
        std::printf("squared error at %u spp: %.5f raw, %.5f filtered\n", spp, raw, filtered);
        CHECK(filtered < raw / 10);
    }
}

// With one sample per frame each pixel updates one of its two chains at a time, and its neighbours the other
// one. If one of them only got the extra samples, the noise of the first frame would never be forgotten where
// there are none. The noise is what two sequences with different seeds disagree about. It must not get worse
// either, nor show the checkerboard or the beat of the two frames.
void chains_take_turns() {
    constexpr std::uint32_t kWidth = 640, kHeight = 360, kFrames = 240;
    std::vector<double> noise[2][kFrames];  // [sequence][frame], of the frames that are looked at
    const auto wanted = [](std::uint32_t k) { return k < 5 || k >= kFrames - 8; };
    for (std::uint32_t s : {0u, 1u}) {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(scene::make_builtin_scene("multilight").session.current());
        auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, 1);
        for (std::uint32_t k = 0; k < kFrames; ++k) {
            config.seed = 1 + 1000 * s + k;
            config.continues = k > 0;
            hal::RenderOutput out;
            backend->render(config, out);
            if (!wanted(k)) continue;
            for (Vec3 c : out.linear) noise[s][k].push_back(tone(c));
        }
    }
    const auto difference = [&](std::uint32_t k, std::size_t i) { return noise[0][k][i] - noise[1][k][i]; };
    const auto product = [&](std::uint32_t j, std::uint32_t k) {
        double sum = 0;
        for (std::size_t i = 0; i < kWidth * kHeight; ++i) sum += difference(j, i) * difference(k, i);
        return sum / (2.0 * kWidth * kHeight);
    };
    double early = 0, late[2] = {}, remembered = 0, checkerboard = 0;
    for (std::uint32_t k = 1; k < 5; ++k) early += product(k, k) / 4;
    for (std::uint32_t k = kFrames - 8; k < kFrames; ++k) {
        late[k % 2] += product(k, k) / 4;
        for (std::uint32_t j = 1; j < 5; ++j)
            remembered += product(j, k) / std::sqrt(product(j, j) * product(k, k)) / 32;
        double sum = 0, total = 0;
        for (std::uint32_t i = 0; i < kWidth * kHeight; ++i) {
            sum += (i % kWidth + i / kWidth) % 2 == 0 ? difference(k, i) : -difference(k, i);
            total += std::abs(difference(k, i));
        }
        checkerboard = std::max(checkerboard, std::abs(sum) / total);
    }
    std::printf("one sample per frame: noise %.6f at first, %.6f and %.6f in turn after %u frames, %.0f%% of it known; "
                "checkerboard %.4f\n", early, late[0], late[1], kFrames, 100 * remembered, checkerboard);
    CHECK(remembered < 0.1);
    CHECK(std::max(late[0], late[1]) < 1.2 * early);
    CHECK(std::abs(late[0] / late[1] - 1) < 0.1);
    CHECK(checkerboard < 0.02);
}

// While the camera moves, every frame looks the history up at places between its pixels, and paths end on what
// the frame before shows. Neither may add up: deep inside a sequence the images have to be as good as at its
// start, where the first frame has taken far more samples. Frames that nobody sees build up such a history.
void late_frames_are_as_good_as_early_ones() {
    constexpr std::uint32_t kWidth = 480, kHeight = 270, kLate = 98;  // the track is back at its start by then
    auto program = scene::make_builtin_scene("multilight");
    auto& session = program.session;
    const scene::Camera base = session.current().state->camera;
    // Something far below the floor that may move: it changes nothing, but the renderer cannot know that.
    const auto mesh = session.reserve_mesh();
    const auto material = session.reserve_material();
    const auto thing = session.reserve_instance();
    const auto place = [](std::uint32_t k) {
        return scene::still(scene::translation({0.01f * static_cast<float>(k), -500, 0}));
    };
    session.commit(scene::SceneDelta()
                       .set_mesh(mesh, scene::make_quad())
                       .set_material(material, scene::make_material(vec3(0.5f)))
                       .set_instance(thing, {mesh, material, place(0)}));
    const auto at = [&](std::uint32_t k, bool moving = false) {
        return session.commit(
            scene::SceneDelta().set_camera(scene::track_camera(base, k)).set_transform(thing, place(moving ? k : 0)));
    };
    auto pt = hal::make_metal_backend();
    std::vector<hal::RenderOutput> references(8);
    for (std::uint32_t k = 0; k < 8; ++k) {
        pt->upload_snapshot(at(k));
        pt->render(settings(kWidth, kHeight, hal::RenderMode::kPathTrace, 2048), references[k]);
    }
    // Mean squared error of the frames from `first` + 2 on, for each tile of 30 x 30 pixels.
    constexpr std::uint32_t kTile = 30, kColumns = kWidth / kTile, kTiles = kColumns * (kHeight / kTile);
    const auto errors = [&](std::uint32_t first, std::uint32_t hidden, bool moving = false) {
        auto backend = hal::make_metal_backend();
        std::vector<double> tiles(kTiles);
        for (std::uint32_t k = first - hidden; k < first + 8; ++k) {
            auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, 1);
            config.seed = 1 + k;
            config.continues = k > first - hidden;
            config.hidden = k < first;
            hal::RenderOutput out;
            backend->upload_snapshot(at(k, moving));
            backend->render(config, out);
            CHECK(out.linear.empty() == config.hidden && out.rgba8.empty() == config.hidden);
            if (k < first + 2) continue;
            for (std::uint32_t i = 0; i < kWidth * kHeight; ++i) {
                const double e = tone(out.linear[i]) - tone(references[k - first].linear[i]);
                tiles[i / kWidth / kTile * kColumns + i % kWidth / kTile] += e * e / (6 * kTile * kTile);
            }
        }
        return tiles;
    };
    const auto mean = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / kTiles; };
    const auto early = errors(0, 0);
    const auto compare = [&](const char* name, const std::vector<double>& tiles, double limit) {
        double worst = 0;
        for (std::size_t i = 0; i < kTiles; ++i) worst = std::max(worst, (tiles[i] - early[i]) / mean(early));
        std::printf("%s: squared error %.5f, %.5f at the start; one tile adds up to %.2f times that\n", name,
                    mean(tiles), mean(early), worst);
        CHECK(mean(tiles) < 1.25 * mean(early));
        CHECK(worst < limit);
    };
    compare("after 98 frames", errors(kLate, kLate), 3);
    compare("after 8 hidden frames", errors(kLate, 8), 3);
    compare("while something moves", errors(0, 0, true), 1.5);
    CHECK(test::throws([&] {
        auto config = settings(16, 16, hal::RenderMode::kPathTrace, 1);
        config.hidden = true;
        hal::RenderOutput out;
        pt->render(config, out);
    }));
}

// Lights are seen at full strength and with sharp edges, whatever the filter does around them. Their outlines
// are the hardest part of the image: the pixels there are measured apart.
void lights_are_not_clamped() {
    for (const char* scene : {"cornell", "multilight"}) {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(scene::make_builtin_scene(scene).session.current());
        hal::RenderOutput reference;
        backend->render(settings(320, 180, hal::RenderMode::kPathTrace, 4096), reference);
        const auto image = sequence(*backend, settings(320, 180, hal::RenderMode::kFast, 1), 3).back();
        float brightest = 0;
        for (Vec3 c : reference.linear) brightest = std::max(brightest, max_component(c));
        CHECK(brightest > 5);
        int lit = 0, outline = 0;
        double worst = 0, worst_outline = 0;
        for (std::size_t i = 0; i < image.linear.size(); ++i) {
            const float strength = max_component(reference.linear[i]) / brightest;
            if (strength < 0.1f) continue;
            const double error = std::abs(luminance(image.linear[i]) - luminance(reference.linear[i])) / brightest;
            ++(strength > 0.98f ? lit : outline);
            double& most = strength > 0.98f ? worst : worst_outline;
            most = std::max(most, error);
        }
        std::printf("%-14s worst error of %d pixels inside lights %.4f, of %d on outlines %.4f of the brightest\n",
                    scene, lit, worst, outline, worst_outline);
        CHECK(lit > 5 && outline > 200);
        CHECK(worst < 0.01 && worst_outline < 0.05);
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

// Turns the first box of the plaza into a blind that hangs under the left half of the lights.
scene::SceneDelta hang_blind(const scene::Snapshot& s) {
    constexpr std::uint32_t kFloor = 0, kFirstBox = 3;
    const auto& instances = s.state->instances;
    CHECK(instances[kFirstBox].value->mesh.index != instances[kFloor].value->mesh.index);
    Affine blind = scene::scaling({12, 0.02f, 13});
    blind.t = vec3(-6, 3.1f, 0);
    return scene::SceneDelta().set_transform({kFirstBox, instances[kFirstBox].generation}, scene::still(blind));
}

void no_ghosts() {
    constexpr std::uint32_t kWidth = 320, kHeight = 180;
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
        {"a blind hides half of them", hang_blind, 0.08, 0.05},  // nothing says that the light has changed
        {"the camera jumps", [](const scene::Snapshot& s) {
             auto camera = s.state->camera;
             camera.position.x += 4;
             return scene::SceneDelta().set_camera(camera);
         }, 0.05, 0.05},
    };
    for (const Event& event : events) {
        auto pt = hal::make_metal_backend();
        auto program = scene::make_builtin_scene("multilight");
        const auto still = program.session.current();
        hal::RenderOutput before, now, image;
        pt->upload_snapshot(still);
        pt->render(pt_config, before);
        const auto changed = program.session.commit(event.change(still));
        pt->upload_snapshot(changed);
        pt->render(pt_config, now);
        for (std::uint32_t spp : {1u, 2u}) {
            auto fast = hal::make_metal_backend();
            const auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, spp);
            fast->upload_snapshot(still);
            sequence(*fast, config, 5);
            fast->upload_snapshot(changed);
            double shares[4];
            for (std::uint32_t k = 0; k < 4; ++k) {
                auto next = config;
                next.seed = 6 + k;
                next.continues = true;
                fast->render(next, image);
                shares[k] = stale_share(image, before, now);
            }
            std::printf("%-27s %u spp: stale share %.3f %.3f %.3f %.3f\n", event.name, spp, shares[0], shares[1],
                        shares[2], shares[3]);
            CHECK(std::abs(shares[0]) < event.at_once);
            CHECK(std::abs(shares[3]) < event.later);
        }
    }

    // A shadow that slides on over a still floor: compared with one frame earlier, all the time.
    std::vector<hal::RenderOutput> references(8);
    std::vector<scene::Snapshot> snapshots;
    auto pt = hal::make_metal_backend();
    auto program = scene::make_builtin_scene("moving_shadow");
    for (int k = 0; k < 8; ++k) {
        snapshots.push_back(program.session.commit(program.evaluate(0.02f * static_cast<float>(k))));
        if (k < 3) continue;
        pt->upload_snapshot(snapshots.back());
        pt->render(pt_config, references[static_cast<std::size_t>(k)]);
    }
    for (std::uint32_t spp : {1u, 2u}) {
        auto fast = hal::make_metal_backend();
        hal::RenderOutput image;
        double worst = 0;
        for (std::size_t k = 0; k < 8; ++k) {
            fast->upload_snapshot(snapshots[k]);
            auto config = settings(kWidth, kHeight, hal::RenderMode::kFast, spp);
            config.seed = 1 + static_cast<std::uint32_t>(k);
            config.continues = k > 0;
            fast->render(config, image);
            CHECK(image.stats.time_mismatch_count == 0);
            if (k > 3) worst = std::max(worst, stale_share(image, references[k - 1], references[k]));
        }
        std::printf("a shadow slides             %u spp: lags by at most %.3f frames\n", spp, worst);
        CHECK(worst < 0.3);
    }
}

void repeatable() {
    const auto snapshot = scene::make_builtin_scene("multilight").session.current();
    auto first = hal::make_metal_backend(), second = hal::make_metal_backend();
    first->upload_snapshot(snapshot);
    second->upload_snapshot(snapshot);

    const auto pt = settings(200, 113, hal::RenderMode::kPathTrace, 4);
    hal::RenderOutput pt_before, pt_after;
    first->render(pt, pt_before);
    for (std::uint32_t spp : {1u, 2u}) {
        const auto config = settings(200, 113, hal::RenderMode::kFast, spp);
        const auto a = sequence(*first, config, 4), b = sequence(*second, config, 4);
        const auto again = sequence(*first, config, 4);
        for (std::size_t k = 0; k < a.size(); ++k) {
            CHECK(same_image(a[k], b[k]));      // depends on nothing but its input
            CHECK(same_image(a[k], again[k]));  // and a new sequence remembers nothing of the old one
        }
        CHECK(!same_image(a[1], a[2]));
    }
    first->render(pt, pt_after);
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

// The history does not smuggle in light that has been scattered more often than allowed.
void paths_keep_to_their_length() {
    for (std::uint32_t bounces : {1u, 2u, 5u, 6u}) {
        auto backend = hal::make_metal_backend();
        backend->upload_snapshot(scene::make_builtin_scene("cornell").session.current());
        auto config = settings(320, 180, hal::RenderMode::kFast, 1);
        config.max_bounces = bounces;
        const double light = sequence(*backend, config, 12).back().stats.mean_luminance;
        config.mode = hal::RenderMode::kPathTrace;
        config.spp = 2048;
        hal::RenderOutput reference;
        backend->render(config, reference);
        const double ratio = light / reference.stats.mean_luminance;
        std::printf("%u bounces: brightness %.4f of the reference\n", bounces, ratio);
        CHECK(std::abs(ratio - 1) < 0.0025);
    }
}

// Odd sizes, odd and large sample counts, no bounces, other resolutions on the way.
void unusual_settings() {
    auto backend = hal::make_metal_backend();
    backend->upload_snapshot(scene::make_builtin_scene("cornell").session.current());
    sequence(*backend, settings(200, 1, hal::RenderMode::kFast, 1), 3);  // too coarse to judge,
    sequence(*backend, settings(1, 200, hal::RenderMode::kFast, 5), 3);  // but it has to survive them
    struct Case {
        std::uint32_t width, height, spp, bounces;
    };
    for (const Case& c : {Case{61, 37, 3, 8}, Case{61, 37, 65, 0}, Case{128, 72, 7, 8}, Case{128, 72, 2, 1},
                          Case{128, 72, 1, 2}, Case{61, 37, 1, 0}}) {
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
        backend->render(settings(64, 64, hal::RenderMode::kFast, 0), out);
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
    chains_take_turns();
    late_frames_are_as_good_as_early_ones();
    lights_are_not_clamped();
    no_ghosts();
    repeatable();
    uploads_do_not_matter();
    paths_keep_to_their_length();
    unusual_settings();
    return test::finish();
}
