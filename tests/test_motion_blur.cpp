// Motion blur: the camera moves continuously while the shutter is open, and so does what is rendered in parts.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>

#include "core/scene_builder.hpp"
#include "glb_arm.hpp"
#include "io/gltf_loader.hpp"
#include "test_util.hpp"

using namespace sora;

namespace {

using scene::Camera;
using scene::MotionTransform;
using scene::operator*;

hal::RenderConfig settings(std::uint32_t width, std::uint32_t height, std::uint32_t spp, std::uint32_t bounces) {
    hal::RenderConfig c;
    c.width = width;
    c.height = height;
    c.spp = spp;
    c.max_bounces = bounces;
    return c;
}

hal::RenderOutput render(hal::RenderBackend& backend, const scene::Snapshot& snapshot, const hal::RenderConfig& config) {
    hal::RenderOutput out;
    backend.upload_snapshot(snapshot);
    backend.render(config, out);
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.time_mismatch_count == 0);
    return out;
}

double mean(const test::Image& image) {
    return std::accumulate(image.begin(), image.end(), 0.0) / static_cast<double>(image.size());
}
// Mean absolute difference as a share of the mean of `b`.
double difference(const test::Image& a, const test::Image& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += std::abs(a[i] - b[i]);
    return sum / static_cast<double>(a.size()) / mean(b);
}
// Means of 4 x 4 pixels, which have little noise left.
test::Image shrink(const test::Image& image, std::size_t width) {
    const std::size_t height = image.size() / 3 / width;
    test::Image small(width / 4 * (height / 4) * 3, 0.0);
    for (std::size_t y = 0; y < height / 4 * 4; ++y)
        for (std::size_t x = 0; x < width / 4 * 4; ++x)
            for (std::size_t k = 0; k < 3; ++k) small[(y / 4 * (width / 4) + x / 4) * 3 + k] += image[(y * width + x) * 3 + k] / 16;
    return small;
}

float distance(Vec3 a, Vec3 b) { return length(a - b); }

const Camera kCamera{{0.4f, 1.3f, 4.0f}, {0, 0.6f, 0}, {0, 1, 0}, 45.0f};

// A lit room corner with a ball and a box. `place` moves all of it, lamp included.
scene::Program room(const std::function<MotionTransform(const Affine&)>& place, const Camera& camera) {
    using namespace scene;
    Builder b;
    const auto add = [&](Mesh mesh, const MaterialDesc& material, const Affine& m) {
        b.instance(b.mesh(std::move(mesh)), b.material(material), place(m));
    };
    add(make_quad(), make_material(vec3(0.7f), 0.8f), scaling(vec3(8.0f)));
    add(make_sphere(3), make_material(vec3(0.9f, 0.3f, 0.2f), 0.4f), translation({-0.7f, 0.6f, 0}) * scaling(vec3(0.6f)));
    add(make_box(), make_material(vec3(0.2f, 0.5f, 0.9f), 0.6f), translation({0.9f, 0.5f, -0.3f}) * rotation_y(0.5f));
    add(make_quad(), make_emitter(vec3(12.0f)), translation({0, 3.5f, 1}) * rotation_x(kPi) * scaling(vec3(1.5f)));
    b.delta.set_environment(vec3(0.15f));
    b.delta.set_camera(camera);
    return b.finish();
}
scene::Program still_room(const Camera& camera) {
    return room([](const Affine& m) { return scene::still(m); }, camera);
}

Camera moving(Camera camera, scene::CameraPose end, float open = 0.0f, float close = 0.5f) {
    camera.end = end;
    camera.shutter_open = open;
    camera.shutter_close = close;
    return camera;
}

void the_path_of_the_camera() {
    // Half a turn is the hardest case of the conversion to an axis; the others are small and typical.
    for (float degrees : {0.01f, 3.0f, 90.0f, 150.0f, 179.0f}) {
        const float a = degrees * kPi / 180.0f;
        const Affine turn = scene::rotation_y(a) * scene::rotation_x(0.0f);
        const Vec3 view{0.3f, 0, -2.0f};
        const scene::CameraPose end{{1, 2, 3}, vec3(1, 2, 3) + transform_vector(turn, view) * 2.0f, {0, 1, 0}};
        const Camera camera = moving({{0, 1, 0}, vec3(0, 1, 0) + view, {0, 1, 0}, 40.0f}, end, 0.0f, 1.0f);

        const Camera last = scene::camera_at(camera, 1.0f), half = scene::camera_at(camera, 0.5f);
        CHECK(distance(last.position, end.position) < 1e-5f);
        CHECK(distance(last.target, end.target) < 2e-5f);
        // Halfway it has turned by half the angle, not shorter and not faster.
        const Vec3 expected = normalize(transform_vector(scene::rotation_y(0.5f * a), view));
        CHECK(distance(normalize(half.target - half.position), expected) < 1e-5f);
        CHECK(distance(half.position, vec3(0.5f, 1.5f, 1.5f)) < 1e-5f);
        CHECK(std::abs(length(half.target - half.position) - 1.5f * length(view)) < 1e-5f);
        CHECK(std::abs(scene::camera_motion(camera).angle - a) < 1e-5f);

        // What the kernels do agrees with camera_at() at every time of a shutter that is open for a part of the frame.
        Camera part = camera;
        part.shutter_open = 0.2f;
        part.shutter_close = 0.7f;
        const CameraBasis open = scene::camera_basis(scene::camera_at(part, 0.2f), 160, 90);
        for (float t : {0.0f, 0.3f, 1.0f}) {
            const Camera now = scene::camera_at(part, 0.2f + 0.5f * t);
            const CameraBasis x = camera_at(open, scene::camera_motion(part), t), y = scene::camera_basis(now, 160, 90);
            CHECK(distance(x.position, y.position) < 1e-5f && distance(x.forward, y.forward) < 1e-5f);
            CHECK(distance(x.right, y.right) < 1e-5f && distance(x.up, y.up) < 1e-5f);
            const Lens lens = lens_at(scene::camera_lens(scene::camera_at(part, 0.2f)), scene::camera_motion(part), t);
            CHECK(std::abs(lens.focus_distance - scene::camera_lens(now).focus_distance) < 1e-5f);
        }
    }
    // Parts of the interval lie side by side.
    const Camera camera = moving(kCamera, scene::pose_of(kCamera), 0.25f, 0.75f);
    CHECK(scene::shutter_part(camera, 0.0f, 0.5f).shutter_close == scene::shutter_part(camera, 0.5f, 1.0f).shutter_open);

    for (auto [open, close] : {std::pair{-0.1f, 0.5f}, {0.5f, 0.4f}, {0.0f, 1.1f}, {0.0f, NAN}})
        CHECK(test::throws([&, open = open, close = close] { scene::validate(moving(kCamera, scene::pose_of(kCamera), open, close)); }));
    CHECK(test::throws([] { scene::validate(moving(kCamera, {{0, 0, 0}, {0, 0, 0}, {0, 1, 0}})); }));
}

// Without motion nothing may change, not even by rounding.
void standing_still(const char* name) {
    auto backend = hal::make_backend(name);
    const auto config = settings(96, 54, 8, 4);
    const auto plain = render(*backend, still_room(kCamera).session.current(), config);
    const scene::CameraPose elsewhere{{1, 1, 4}, {0, 0.5f, 0}, {0, 1, 0}};
    const Camera cameras[] = {
        moving(kCamera, elsewhere, 0.0f, 0.0f),              // shutter angle 0
        moving(kCamera, scene::pose_of(kCamera), 0.0f, 0.5f),  // open, but the camera stays
    };
    for (const Camera& camera : cameras) {
        auto program = still_room(camera);
        CHECK((scene::features(*program.session.current().state) & kFeatureCameraMotion) == 0);
        const auto out = render(*backend, program.session.current(), config);
        CHECK(out.linear == plain.linear && out.rgba8 == plain.rgba8);
        hal::RenderOutput stepped;
        hal::render_in_steps(*backend, program.session, config, 1,
                             [](float, float) { return scene::SceneDelta{}; }, stepped);
        CHECK(stepped.linear == plain.linear && stepped.rgba8 == plain.rgba8);
    }
}

// Only relative motion can be seen: a camera that moves by +v sees what a camera at rest sees of a world that moves by -v.
void camera_or_world(const char* name) {
    auto backend = hal::make_backend(name);
    const auto config = settings(96, 54, 32, 3);
    const Vec3 frame_step{0.8f, 0.2f, -0.5f};
    const Vec3 v = frame_step * 0.5f;  // while the shutter is open for half of the frame
    auto by_camera = still_room(
        moving(kCamera, {kCamera.position + frame_step, kCamera.target + frame_step, kCamera.up}));
    auto by_world = room([&](const Affine& m) { return MotionTransform{m, scene::translation(-v) * m}; }, kCamera);
    const auto a = test::to_image(render(*backend, by_camera.session.current(), config));
    const auto b = test::to_image(render(*backend, by_world.session.current(), config));
    const auto still = test::to_image(render(*backend, still_room(kCamera).session.current(), config));
    std::printf("%-5s travel: %.5f between camera and world, %.3f to the still image\n", name, difference(a, b),
                difference(shrink(still, 96), shrink(b, 96)));
    CHECK(difference(a, b) < 0.005);  // the same random numbers, so all but a few paths are the same
    CHECK(difference(shrink(still, 96), shrink(b, 96)) > 0.05);

    // Turning: here the world goes in parts, with a matrix that is interpolated over a few degrees at a time.
    constexpr float kTurn = 0.7f;
    const auto pivot = [&](float angle) {
        return scene::translation(kCamera.position) * scene::rotation_y(angle) * scene::translation(-kCamera.position);
    };
    const Vec3 view = kCamera.target - kCamera.position;
    const auto turned = scene::CameraPose{
        kCamera.position, kCamera.position + transform_vector(scene::rotation_y(kTurn), view), kCamera.up};
    const auto many = settings(96, 54, 128, 3);
    auto panning = still_room(moving(kCamera, turned, 0.0f, 1.0f));
    const auto c = test::to_image(render(*backend, panning.session.current(), many));
    auto spinning = still_room(kCamera);
    std::vector<Affine> places;
    for (const auto& slot : spinning.session.current().state->instances) places.push_back(slot.value->transform.open);
    hal::RenderOutput out;
    hal::render_in_steps(*backend, spinning.session, many, 8, [&](float from, float to) {
        scene::SceneDelta delta;
        for (std::uint32_t i = 0; i < places.size(); ++i)
            delta.set_transform({i, 1}, {pivot(-kTurn * from) * places[i], pivot(-kTurn * to) * places[i]});
        return delta;
    }, out);
    CHECK(out.stats.nan_count == 0 && out.stats.samples == std::uint64_t{96} * 54 * 128);
    const auto d = test::to_image(out);
    std::printf("%-5s turn: %.4f between camera and world, %.3f to the still image\n", name,
                difference(shrink(c, 96), shrink(d, 96)), difference(shrink(still, 96), shrink(d, 96)));
    CHECK(difference(shrink(c, 96), shrink(d, 96)) < 0.02);
    CHECK(difference(shrink(still, 96), shrink(d, 96)) > 0.1);
}

// A thin upright lamp in the dark, while the camera pans past it. The streak it draws has the same brightness all along;
// a mean of a few still images would be a row of separate lines.
void an_unbroken_streak(const char* name) {
    using namespace scene;
    auto backend = hal::make_backend(name);
    constexpr std::uint32_t kWidth = 128, kHeight = 8;
    const auto config = settings(kWidth, kHeight, 1024, 0);
    Camera camera{{0, 0, 5}, {0, 0, 0}, {0, 1, 0}, 4.0f};
    const float pan = 0.7f * std::atan(half_height_tan(camera) * kWidth / kHeight);  // to either side
    const auto looking = [&](float angle) { return CameraPose{camera.position, camera.position + transform_vector(rotation_y(angle), {0, 0, -5}), {0, 1, 0}}; };
    const auto lamp = [](const Camera& c) {
        Builder b;
        b.instance(b.mesh(make_quad()), b.material(make_emitter(vec3(100.0f))),
                   rotation_x(0.5f * kPi) * scaling({0.05f, 1, 4}));
        b.delta.set_camera(c);
        return b.finish();
    };
    // The darkest column of the inner part of the streak, as a share of the mean there.
    const auto evenness = [&](const test::Image& image) {
        std::vector<double> columns;
        for (std::uint32_t x = kWidth / 4; x < kWidth * 3 / 4; ++x) {
            columns.push_back(0.0);
            for (std::uint32_t y = 0; y < kHeight; ++y) columns.back() += image[(y * kWidth + x) * 3];
        }
        return std::pair{*std::min_element(columns.begin(), columns.end()) / mean(columns),
                         *std::max_element(columns.begin(), columns.end()) / mean(columns)};
    };
    const auto at = [&](float angle) {
        const CameraPose p = looking(angle);
        camera.position = p.position, camera.target = p.target;
        return camera;
    };
    Camera panning = at(-pan);
    panning = moving(panning, looking(3.0f * pan), 0.0f, 0.5f);
    const auto [darkest, brightest] = evenness(test::to_image(render(*backend, lamp(panning).session.current(), config)));

    constexpr int kStills = 8;
    test::Image sum(std::size_t{kWidth} * kHeight * 3, 0.0);
    for (int k = 0; k < kStills; ++k) {
        const auto still = lamp(at(-pan + 2.0f * pan * (static_cast<float>(k) + 0.5f) / kStills));
        const auto image = test::to_image(render(*backend, still.session.current(), config));
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += image[i] / kStills;
    }
    const auto [dark_control, bright_control] = evenness(sum);
    std::printf("%-5s streak: %.3f to %.3f of its mean; as %d stills %.3f to %.3f\n", name, darkest, brightest, kStills,
                dark_control, bright_control);
    CHECK(darkest > 0.85 && brightest < 1.15);
    CHECK(dark_control < 0.01 && bright_control > 3.0);
}

// Everything at once: a camera that travels, turns, rolls and refocuses, behind a lens, and things that move themselves.
void both_backends_agree() {
    Camera camera = moving(kCamera, {{0.9f, 1.5f, 3.2f}, {0.3f, 0.5f, 0.2f}, {0.2f, 1, 0}}, 0.1f, 0.9f);
    camera.aperture_radius = 0.05f;
    camera.distortion_k1 = -0.05f;
    int index = 0;
    auto program = room([&](const Affine& m) {
        const bool moves = ++index > 1;  // all but the floor
        return MotionTransform{m, moves ? scene::translation({0.1f * static_cast<float>(index), 0.2f, 0}) * m : m};
    }, camera);
    const auto config = settings(96, 54, 32, 4);
    auto cpu = hal::make_cpu_backend();
    auto metal = hal::make_metal_backend();
    const auto a = test::to_image(render(*cpu, program.session.current(), config));
    const auto b = test::to_image(render(*metal, program.session.current(), config));
    camera.shutter_close = camera.shutter_open;
    const auto still = test::to_image(render(*metal, program.session.commit(scene::SceneDelta().set_camera(camera)), config));
    std::printf("cpu and metal: %.5f apart, %.3f without the motion of the camera\n", difference(a, b),
                difference(shrink(still, 96), shrink(b, 96)));
    CHECK(difference(a, b) < 0.01);
    CHECK(difference(shrink(still, 96), shrink(b, 96)) > 0.05);
}

// A rod that turns by 90 degrees a second around its end, lit from everywhere.
std::vector<std::uint8_t> rod() {
    test::arm::Glb g;
    const int points = g.add(std::vector<float>{0, -0.1f, 0, 2, -0.1f, 0, 2, 0.1f, 0, 0, 0.1f, 0}, 5126, "VEC3", 3);
    const int index = g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
    const int times = g.add(std::vector<float>{0, 1}, 5126, "SCALAR", 1);
    const float h = std::sqrt(0.5f);
    const int turns = g.add(std::vector<float>{0, 0, 0, 1, 0, 0, h, h}, 5126, "VEC4", 4);
    const auto n = [](int v) { return std::to_string(v); };
    return g.finish("\"nodes\":[{\"mesh\":0},{\"camera\":0,\"translation\":[1,1,5]}],"
                    "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.6,\"znear\":0.1}}],"
                    "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.05,0.05,0.05,1],\"metallicFactor\":0}}],"
                    "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":" + n(points) + "},\"indices\":" + n(index) +
                    ",\"material\":0}]}],"
                    "\"animations\":[{\"samplers\":[{\"input\":" + n(times) + ",\"output\":" + n(turns) + "}],"
                    "\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"rotation\"}}]}]");
}

io::GltfScene load(const std::string& file, const std::vector<std::uint8_t>& data) {
    const std::string path = (std::filesystem::temp_directory_path() / file).string();
    test::arm::write(path, data);
    io::GltfScene scene = io::load_gltf(path);
    std::filesystem::remove(path);
    return scene;
}

void animated_files() {
    const auto turning = load("sora_test_motion_blur_rod.glb", rod());
    const auto bending = load("sora_test_motion_blur_arm.glb", test::arm::glb());

    // As many parts as the angle needs, and more for skins only if they move at all.
    CHECK(turning.shutter_steps(0.25f, 0.25f, 8) == 1);
    CHECK(turning.shutter_steps(0.0f, 0.04f, 8) == 1);
    const std::uint32_t quarter = turning.shutter_steps(0.0f, 1.0f, 8);
    CHECK(quarter >= 18 && quarter <= 19);
    CHECK(turning.shutter_steps(2.0f, 3.0f, 8) == 1);  // the animation is over
    CHECK(bending.shutter_steps(0.1f, 0.2f, 8) == 8);
    CHECK(bending.shutter_steps(1.0f, 1.1f, 8) == 1);

    // Within a part the rod keeps its length.
    auto session = load("sora_test_motion_blur_rod.glb", rod()).program.session;
    const auto place = [&](float open, float close) {
        return session.commit(turning.evaluate_between(open, close)).state->instances[0].value->transform;
    };
    const MotionTransform part = place(0.5f, 0.5f + 1.0f / 18.0f);
    CHECK(!(part.open == part.close));
    CHECK(part.close == place(0.5f + 1.0f / 18.0f, 0.7f).open);
    CHECK(std::abs(length(lerp(part.open, part.close, 0.5f).c0) - 1.0f) < 0.0015f);
    CHECK(place(0.3f, 0.3f) == scene::still(place(0.3f, 0.4f).open));

    // Both against the mean of many instants, which converges to the same image.
    for (const char* name : {"cpu", "metal"}) {
        auto backend = hal::make_backend(name);
        const auto compare = [&](const char* what, io::GltfScene file, float open, float close, double limit) {
            const auto config = settings(96, 54, 256, 1);
            hal::RenderOutput out;
            auto& own = file.program.session;
            hal::render_in_steps(*backend, own, config, file.shutter_steps(open, close, 8), [&](float from, float to) {
                return file.evaluate_between(f_lerp(open, close, from), f_lerp(open, close, to));
            }, out);
            CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0);
            constexpr int kInstants = 128;
            test::Image expected(std::size_t{96} * 54 * 3, 0.0);
            auto few = settings(96, 54, 4, 1);
            for (int k = 0; k < kInstants; ++k) {
                few.seed = 100 + static_cast<std::uint32_t>(k);
                const float time = f_lerp(open, close, (static_cast<float>(k) + 0.5f) / kInstants);
                const auto image = test::to_image(render(*backend, own.commit(file.program.evaluate(time)), few));
                for (std::size_t i = 0; i < image.size(); ++i) expected[i] += image[i] / kInstants;
            }
            const auto still = test::to_image(render(*backend, own.commit(file.program.evaluate(open)), config));
            const double off = difference(shrink(test::to_image(out), 96), shrink(expected, 96));
            const double without = difference(shrink(still, 96), shrink(expected, 96));
            std::printf("%-5s %s: %.4f from the mean of %d instants, %.3f without motion blur\n", name, what, off, kInstants,
                        without);
            CHECK(off < limit && without > 4.0 * limit);
        };
        compare("turning rod", load("sora_test_motion_blur_rod.glb", rod()), 0.0f, 1.0f, 0.005);
        compare("bending arm", load("sora_test_motion_blur_arm.glb", test::arm::glb()), 0.05f, 0.35f, 0.005);
    }
}

// A plate at the origin that one node animation moves, before a camera that another one moves. Without a lamp the
// environment lights it.
std::vector<std::uint8_t> plate(const std::string& path, const std::string& interpolation, const std::vector<float>& times,
                                const std::vector<float>& values, int node = 0, bool shines = false) {
    test::arm::Glb g;
    const int points = g.add(std::vector<float>{-1, -0.2f, 0, 1, -0.2f, 0, 1, 0.2f, 0, -1, 0.2f, 0}, 5126, "VEC3", 3);
    const int index = g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
    const int keys = g.add(times, 5126, "SCALAR", 1);
    const bool turns = path == "rotation";
    const int poses = g.add(values, 5126, turns ? "VEC4" : "VEC3", turns ? 4 : 3);
    const auto n = [](int v) { return std::to_string(v); };
    return g.finish("\"nodes\":[{\"mesh\":0},{\"camera\":0,\"translation\":[0,0,5]}],"
                    "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.6,\"znear\":0.1}}],"
                    "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.05,0.05,0.05,1],\"metallicFactor\":0}" +
                    std::string(shines ? ",\"emissiveFactor\":[1,1,1]" : "") + "}],"
                    "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":" + n(points) + "},\"indices\":" + n(index) +
                    ",\"material\":0}]}],"
                    "\"animations\":[{\"samplers\":[{\"input\":" + n(keys) + ",\"output\":" + n(poses) +
                    ",\"interpolation\":\"" + interpolation + "\"}],"
                    "\"channels\":[{\"sampler\":0,\"target\":{\"node\":" + n(node) + ",\"path\":\"" + path + "\"}}]}]");
}

// The transform of the plate in the part of the interval [open, close] from one share of it to another.
MotionTransform plate_in(const io::GltfScene& scene, float open, float close, float from = 0.0f, float to = 1.0f) {
    auto session = scene.program.session;
    return session.commit(scene.evaluate_between(f_lerp(open, close, from), f_lerp(open, close, to))).state->instances[0]
        .value->transform;
}
float degrees_between(Vec3 a, Vec3 b) { return std::atan2(length(cross(a, b)), dot(a, b)) * 180.0f / kPi; }

void half_turns() {
    // Its axes are exactly opposite, so the sine between them is zero and the matrix halfway is singular.
    const auto scene = load("sora_test_half_turn.glb", plate("rotation", "LINEAR", {0, 1}, {0, 0, 0, 1, 0, 0, 1, 0}, 0, true));
    const MotionTransform whole = plate_in(scene, 0, 1);
    CHECK(whole.open == whole.close && whole.open.c0.x == 1.0f);
    CHECK(scene.shutter_steps(0, 1, 8) >= 36 && scene.shutter_steps(0, 1, 8) <= 38);
    for (const char* name : {"cpu", "metal"}) {
        auto backend = hal::make_backend(name);
        auto session = scene.program.session;
        for (const std::vector<float>& cuts : {std::vector<float>{0, 1}, scene.shutter_cuts(0, 1, 8)}) {
            hal::RenderOutput out;
            hal::render_in_steps(*backend, session, settings(48, 27, 64, 2), cuts,
                                 [&](float from, float to) { return scene.evaluate_between(from, to); }, out);
            CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0 && out.stats.mean_luminance > 0);
        }
    }
}

// Nothing turns by more than 5 degrees within a part, however unevenly it turns.
void uneven_turns() {
    const float h = std::sqrt(0.5f);
    const std::vector<float> quarter = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, h, h, 0, 0, h, h};
    // In-tangent, value and out-tangent of two keys: slow at both ends, fast in between.
    const std::vector<float> spline = {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, h, h, 0, 0, 0, 0};
    // A swing and back again: at the end of the interval it is where it began.
    const std::vector<float> swing = {0, 0, 0, 1, 0, 0, h, h, 0, 0, 0, 1};
    const struct {
        const char* name;
        std::vector<std::uint8_t> file;
        double angle;
    } cases[] = {{"sudden quarter", plate("rotation", "LINEAR", {0, 0.45f, 0.55f, 1}, quarter), 90},
                 {"very sudden", plate("rotation", "LINEAR", {0, 0.5f, 0.501f, 1}, quarter), 90},
                 {"spline", plate("rotation", "CUBICSPLINE", {0, 1}, spline), 90},
                 {"swing", plate("rotation", "LINEAR", {0, 0.3f, 1}, swing), 180}};
    for (const auto& c : cases) {
        const auto scene = load("sora_test_uneven_turn.glb", c.file);
        const std::vector<float> cuts = scene.shutter_cuts(0, 1, 8);
        float most = 0, sum = 0, shortest = 1;
        for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
            const MotionTransform part = plate_in(scene, 0, 1, cuts[k], cuts[k + 1]);
            const float angle = degrees_between(part.open.c0, part.close.c0);
            most = std::max(most, angle);
            sum += angle;
            shortest = std::min(shortest, length(lerp(part.open, part.close, 0.5f).c0));
        }
        std::printf("%s: %zu parts, %.2f degrees at most, %.1f in all, length %.5f\n", c.name, cuts.size() - 1, most, sum, shortest);
        CHECK(cuts.front() == 0.0f && cuts.back() == 1.0f && cuts.size() - 1 <= 40);
        CHECK(most <= 5.0f && std::abs(sum - c.angle) < 5.0 && shortest > 0.999f);
    }
    // Parts of equal length need to be as short as the fastest moment asks for.
    const auto sudden = load("sora_test_uneven_turn.glb", plate("rotation", "LINEAR", {0, 0.4f, 0.8f, 1}, quarter));
    const std::uint32_t steps = sudden.shutter_steps(0, 1, 8);
    for (std::uint32_t k = 0; k < steps; ++k) {
        const MotionTransform part = plate_in(sudden, 0, 1, static_cast<float>(k) / static_cast<float>(steps),
                                              static_cast<float>(k + 1) / static_cast<float>(steps));
        CHECK(degrees_between(part.open.c0, part.close.c0) <= 5.0f);
    }
    // More than the parts allow is still divided, and never into more.
    std::vector<float> times, spins;
    for (int k = 0; k <= 40; ++k) {
        times.push_back(static_cast<float>(k) / 40);
        const float a = static_cast<float>(k) * kPi / 4;
        spins.insert(spins.end(), {0, 0, std::sin(a), std::cos(a)});
    }
    const std::vector<float> many = load("sora_test_uneven_turn.glb", plate("rotation", "LINEAR", times, spins)).shutter_cuts(0, 1, 8);
    CHECK(many.size() > 48 && many.size() <= 65);
}

// A key without interpolation is a cut: things are in one place and then in another, never on the way.
void jumps() {
    const std::vector<float> there = {-0.8f, 0, 0, 0.9f, 0, 0};
    const auto scene = load("sora_test_jump.glb", plate("translation", "STEP", {0, 0.25f}, there));
    const std::vector<float> cuts = scene.shutter_cuts(0, 1, 8);
    CHECK(cuts.size() == 3 && std::abs(cuts[1] - 0.25f) < 1e-6f);
    const MotionTransform before = plate_in(scene, 0, 1, 0, cuts[1]), after = plate_in(scene, 0, 1, cuts[1], 1);
    CHECK(before.open == before.close && before.open.t.x == -0.8f && after.open == after.close && after.open.t.x == 0.9f);
    // Without a cut there, it stays where it is for longer.
    const MotionTransform whole = plate_in(scene, 0, 1);
    CHECK(whole.open == whole.close && whole.open.t.x == 0.9f);
    // No cut where nothing jumps: before and after the key, right at it, or if the value stays the same.
    for (auto [open, close] : {std::pair{0.0f, 0.2f}, {0.0f, 0.25f}, {0.25f, 0.5f}, {0.3f, 0.5f}})
        CHECK(scene.shutter_cuts(open, close, 8).size() == 2);
    CHECK(plate_in(scene, 0, 0.25f).close.t.x == -0.8f && plate_in(scene, 0.25f, 0.5f).open.t.x == 0.9f);
    const auto calm = load("sora_test_jump.glb", plate("translation", "STEP", {0, 0.5f}, {1, 0, 0, 1, 0, 0}));
    CHECK(calm.shutter_cuts(0, 1, 8).size() == 2);

    // The camera likewise.
    const auto shot = load("sora_test_jump.glb", plate("translation", "STEP", {0, 0.25f}, {0, 0, 5, 1, 0, 3}, 1));
    CHECK(shot.shutter_cuts(0, 1, 8).size() == 3);
    const Camera first = shot.camera_between(0, 0.25f), second = shot.camera_between(0.25f, 1);
    CHECK(first.position.z == 5 && scene::camera_motion(first).travel == vec3(0.0f));
    CHECK(second.position.z == 3 && scene::camera_motion(second).travel == vec3(0.0f));
    // One that does move goes from where it is at shutter open to where it is at shutter close.
    const Camera dolly = load("sora_test_jump.glb", plate("translation", "LINEAR", {0, 1}, {0, 0, 5, 0, 0, 1}, 1)).camera_between(0.25f, 0.5f);
    CHECK(std::abs(dolly.position.z - 4) < 1e-6f && dolly.end && std::abs(dolly.end->position.z - 3) < 1e-6f);
    CHECK(dolly.shutter_open == 0.0f && dolly.shutter_close == 1.0f);

    // The image is the mean of both places by the time that is spent there.
    for (const char* name : {"cpu", "metal"})
        for (const io::GltfScene* s : {&scene, &shot}) {
            auto backend = hal::make_backend(name);
            const auto config = settings(96, 54, 256, 1);
            const auto render_cuts = [&](float open, float close) {
                auto session = s->program.session;
                hal::RenderOutput out;
                hal::render_in_steps(*backend, session, config, s->shutter_cuts(open, close, 8), [&](float from, float to) {
                    return s->evaluate_between(f_lerp(open, close, from), f_lerp(open, close, to));
                }, out);
                CHECK(out.stats.nan_count == 0 && out.stats.samples == std::uint64_t{96} * 54 * 256);
                return test::to_image(out);
            };
            const auto both = render_cuts(0, 1), a = render_cuts(0, 0.2f), b = render_cuts(0.3f, 1);
            test::Image expected(both.size());
            for (std::size_t i = 0; i < both.size(); ++i) expected[i] = 0.25 * a[i] + 0.75 * b[i];
            const double off = difference(shrink(both, 96), shrink(expected, 96));
            std::printf("%-5s jump of the %s: %.4f from the mean of both places\n", name, s == &scene ? "plate" : "camera", off);
            CHECK(off < 0.005);
        }
}

// Parts of any length count by it, also when they have more or fewer samples than their share.
void parts_of_any_length() {
    using namespace scene;
    CHECK(fewer_cuts({0, 0.1f, 0.2f, 0.9f, 1}, 9).size() == 5);
    CHECK((fewer_cuts({0, 0.1f, 0.2f, 0.9f, 1}, 3) == std::vector<float>{0, 0.2f, 0.9f, 1}));
    CHECK((fewer_cuts({0, 0.1f, 0.2f, 0.9f, 1}, 1) == std::vector<float>{0, 1}));
    auto cpu = hal::make_cpu_backend();
    Builder b;
    b.instance(b.mesh(make_quad()), b.material(make_material(vec3(0.5f))), translation({0, -100, 0}));
    auto program = b.finish();
    for (std::uint32_t spp : {1u, 2u, 3u, 5u, 16u, 100u}) {
        auto config = settings(8, 8, spp, 0);
        std::vector<float> seen = {0.0f};
        hal::RenderOutput out;
        hal::render_in_steps(*cpu, program.session, config, {0, 0.01f, 0.015f, 0.4f, 1}, [&](float from, float to) {
            CHECK(from == seen.back());
            seen.push_back(to);
            return SceneDelta().set_environment(vec3(from + to));  // on average over the interval, one
        }, out);
        CHECK(seen.size() == std::min(spp, 4u) + 1 && seen.back() == 1.0f && out.stats.samples == 64 * spp);
        for (Vec3 c : out.linear) CHECK(std::abs(c.x - 1.0f) < 1e-5f);
    }
    const auto still = [](float, float) { return SceneDelta(); };
    hal::RenderOutput out;
    for (const std::vector<float>& bad : {std::vector<float>{}, {0}, {0, 0.5f}, {0.1f, 1}, {0, 0.5f, 0.5f, 1}, {0, NAN, 1}})
        CHECK(test::throws([&] { hal::render_in_steps(*cpu, program.session, settings(8, 8, 4, 0), bad, still, out); }));
}

// Every sample counts the same, however they are divided up, and the look is applied once, to the finished image.
void uneven_parts() {
    using namespace scene;
    auto cpu = hal::make_cpu_backend();
    auto metal = hal::make_metal_backend();
    auto config = settings(16, 16, 10, 0);
    config.look.bloom = 0.5f;
    config.look.grain = 0.3f;
    config.exposure_ev = 1.0f;
    for (hal::RenderBackend* backend : {cpu.get(), metal.get()}) {
        Builder b;
        b.instance(b.mesh(make_quad()), b.material(make_material(vec3(0.5f))), translation({0, -100, 0}));
        auto program = b.finish();
        std::vector<std::pair<float, float>> parts;
        hal::RenderOutput out;
        // Brightness follows time, so the mean is that at half time: 0 to 1 in the middle of every part.
        hal::render_in_steps(*backend, program.session, config, 4, [&](float from, float to) {
            parts.push_back({from, to});
            return SceneDelta().set_environment(vec3(from + to));
        }, out);
        CHECK(parts.size() == 4 && parts.front().first == 0.0f && parts.back().second == 1.0f);
        for (std::size_t k = 1; k < parts.size(); ++k) CHECK(parts[k].first == parts[k - 1].second);
        for (Vec3 c : out.linear) CHECK(std::abs(c.x - 1.0f) < 1e-5f);
        CHECK(out.stats.samples == 16 * 16 * 10 && std::abs(out.stats.mean_luminance - 1.0) < 1e-5);

        const auto whole = render(*cpu, program.session.commit(SceneDelta().set_environment(vec3(1.0f))), config);
        int most = 0;
        for (std::size_t i = 0; i < whole.rgba8.size(); ++i) most = std::max(most, std::abs(whole.rgba8[i] - out.rgba8[i]));
        CHECK(most <= 1);

        // Never more parts than samples.
        parts.clear();
        config.spp = 3;
        hal::render_in_steps(*backend, program.session, config, 64, [&](float from, float to) {
            parts.push_back({from, to});
            return SceneDelta();
        }, out);
        CHECK(parts.size() == 3);
        config.spp = 10;
    }
    config.mode = hal::RenderMode::kFast;
    config.look = {};
    auto program = still_room(kCamera);
    hal::RenderOutput out;
    CHECK(test::throws([&] {
        hal::render_in_steps(*metal, program.session, config, 2, [](float, float) { return SceneDelta(); }, out);
    }));
}

void files() {
    const std::string path = (std::filesystem::temp_directory_path() / "sora_test_motion_blur.json").string();
    const auto write = [&](const std::string& text) { std::ofstream(path) << text; };
    const auto camera = [&](const std::string& keys) {
        write("{\"camera\":{\"position\":[0,0,5],\"target\":[0,0,0]," + keys + "},\"meshes\":{\"q\":{\"primitive\":\"quad\"}},"
              "\"instances\":[{\"mesh\":\"q\"}]}");
        return io::load_scene(path).session.current().state->camera;
    };
    const Camera film = camera("\"shutter_angle\":180,\"position_end\":[1,0,5],\"target_end\":[1,0,0]");
    CHECK(film.shutter_open == 0.0f && film.shutter_close == 0.5f);
    CHECK(film.end && *film.end == (scene::CameraPose{{1, 0, 5}, {1, 0, 0}, {0, 1, 0}}));
    const Camera late = camera("\"shutter_open\":0.25,\"shutter_close\":0.75");
    CHECK(late.shutter_open == 0.25f && late.shutter_close == 0.75f && !late.end);
    CHECK(test::throws([&] { camera("\"shutter_angle\":361"); }));
    CHECK(test::throws([&] { camera("\"shutter_angle\":90,\"shutter_close\":0.5"); }));
    CHECK(test::throws([&] { camera("\"shutter_open\":0.5,\"shutter_close\":0.25"); }));

    write("{\"shutter_angle\":90,\"shutter_steps\":4}");
    const io::Shot shot = io::load_shot(path);
    CHECK(shot.shutter_angle == 90.0f && shot.shutter_steps == 4u);
    write("{\"shutter_angle\":-1}");
    CHECK(test::throws([&] { io::load_shot(path); }));
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    the_path_of_the_camera();
    for (const char* name : {"cpu", "metal"}) {
        standing_still(name);
        camera_or_world(name);
        an_unbroken_streak(name);
    }
    both_backends_agree();
    animated_files();
    half_turns();
    uneven_turns();
    jumps();
    parts_of_any_length();
    uneven_parts();
    files();
    return test::finish();
}
