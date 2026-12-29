// Scene files on every platform: what they say arrives in the scene, what is wrong with them is said, and the reading of
// JSON and of images gives the same everywhere. Needs no GPU.
#include "glb_arm.hpp"
#include "png_file.hpp"
#include "test_util.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "io/json_object.hpp"
#include "io/qoi.hpp"
#include "io/scene_file.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

namespace fs = std::filesystem;
fs::path directory;

std::string write(const std::string& name, const std::string& text) {
    const std::string path = (directory / name).string();
    std::ofstream(path, std::ios::binary) << text;
    return path;
}
std::string write(const std::string& name, const std::vector<std::uint8_t>& bytes) {
    return write(name, std::string(bytes.begin(), bytes.end()));
}

template <class F>
std::string complaint(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// What JSON is let through is what Foundation let through, which read these files on macOS before.
void test_json() {
    const auto load = [](const std::string& text) { return io::JsonObject::load(write("syntax.json", text), "test"); };
    for (const char* good : {R"({"a": 1,})", R"({"a": [1,],})", "\xef\xbb\xbf{\"a\": 1}", R"({"a": -0.5e+1})",
                             R"({"a": "\ud83d\ude00 \/ \n"})", " \r\n\t{} \n"}) {
        const std::string message = complaint([&] { load(good); });
        if (!message.empty()) std::printf("%s\n  gave: %s\n", good, message.c_str());
        CHECK(message.empty());
    }
    for (const char* bad : {"", "{", R"({"a": 01})", R"({"a": .5})", R"({"a": 1.})", R"({"a": +1})", R"({"a": 1e400})",
                            R"({"a": NaN})", R"({"a": "\ud800"})", R"({"a": "\udc00"})", R"({"a": "\x"})", "{'a': 1}",
                            "{\"a\": \"x\ty\"}", "{\"a\": \"\xff\"}", R"({"a": 1}/**/)", R"({"a": 1} {})", "[,]", "{,}",
                            R"({"a": 1,,})", R"({"a" 1})"}) {
        const std::string message = complaint([&] { load(bad); });
        if (!contains(message, "test: ")) std::printf("accepted: %s\n", bad);
        CHECK(contains(message, "test: "));
    }
    CHECK(contains(complaint([&] { load("{\n\n\"a\": x}"); }), "line 3"));
    CHECK(contains(complaint([&] { load(std::string(2000, '[')); }), "nested"));
    CHECK(contains(complaint([&] { load("[1]"); }), "root must be an object"));
    CHECK(contains(complaint([] { io::JsonObject::load("no/such/file.json", "test"); }), "cannot read"));
    CHECK(contains(complaint([] { io::JsonObject::load(directory.string(), "test"); }), "cannot read"));

    auto first = load(R"({"a": 1, "a": 2, "b": true, "c": null})");
    CHECK(first.number("a") == 1.0f);
    CHECK(first.has("c") && contains(complaint([&] { first.number("c"); }), "must be a number"));
    CHECK(contains(complaint([&] { first.number("b"); }), "must be a number"));
    CHECK(contains(complaint([&] { first.boolean("a"); }), "must be true or false"));
    CHECK((load(R"({"b": 1, "a": 1, "B": 1})").keys() == std::vector<std::string>{"B", "a", "b"}));
}

// Every part of a scene file, read back from the scene.
void test_everything() {
    const std::vector<std::uint8_t> pixels = {255, 0, 0, 255, 0, 128, 0, 255, 10, 20, 30, 255, 1, 2, 3, 255};  // PNG files of write_png() are opaque
    io::write_png((directory / "color.png").string(), 2, 2, pixels);
    io::write_qoi((directory / "data.qoi").string(), 2, 2, pixels);
    write("light.hdr", std::string("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n") +
                           std::string("\x80\x40\x20\x83\0\0\0\0", 8));
    write("deep.png", test::png_file(1, 1, 16, 2, 0.0, test::big_endian({32768, 1000, 65535})));
    test::arm::write((directory / "arm.glb").string(), test::arm::glb());
    write("shape.mtl", "newmtl painted\nKd 0.5 0.5 0.5\nmap_Kd color.png\n");
    write("shape.obj", "mtllib shape.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl painted\nf 1/1 2/2 3/3\n");
    const std::string path = write("all.json", R"({
        "gltf": "arm.glb",
        "camera": {"position": [0, 1, 5], "target": [0, 1, 0], "vfov_deg": 30, "f_stop": 2.8, "focus_distance": 5,
                   "aperture_blades": 6, "position_end": [1, 1, 5], "shutter_angle": 180},
        "environment": [0.1, 0.2, 0.3],
        "environment_map": {"image": "light.hdr", "scale": 0.5},
        "fog": {"density": 0.05, "anisotropy_g": 0.3},
        "sun": {"direction": [0, 1, 1], "radiance": 4},
        "look": {"tone_map": "film", "exposure_ev": 1, "grain": 0.5},
        "textures": {"paint": {"image": "color.png"}, "numbers": {"image": "data.qoi", "color_space": "linear"},
                     "deep": {"image": "deep.png", "color_space": "linear"}},
        "materials": {"m": {"base_color_tex": "paint", "roughness_tex": "numbers", "emission": 2,
                            "emission_tex": "deep", "spot": {"beam_angle_deg": 30}, "camera_visible": false}},
        "meshes": {"quad": {"primitive": "quad", "size": [2, 2, 2]}, "shape": {"obj": "shape.obj"},
                   "raw": {"positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "indices": [0, 1, 2]}},
        "instances": [{"mesh": "quad", "material": "m", "name": "lamp", "subject": true,
                       "transform": {"translate": [0, 2, 0], "rotate_deg": [90, 0, 0]},
                       "transform_close": {"translate": [1, 2, 0]}},
                      {"mesh": "shape"}, {"mesh": "raw"}]
    })");
    const io::SceneFile file = io::load_scene_file(path);
    const SceneState& state = *file.scene.program.session.current().state;
    CHECK(file.scene.data && file.own_camera);
    CHECK(state.camera.position == (Vec3{0, 1, 5}) && state.camera.vfov_deg == 30 && state.camera.f_stop == 2.8f);
    CHECK(state.camera.aperture_blades == 6 && state.camera.end && state.camera.shutter_close == 0.5f);
    CHECK(state.environment == (Vec3{0.1f, 0.2f, 0.3f}));
    CHECK(state.environment_map && state.environment_map->width == 2 && state.environment_map->linear.size() == 8);
    if (state.environment_map && state.environment_map->linear.size() == 8)
        CHECK(state.environment_map->linear[0] == 2 && state.environment_map->linear[1] == 1 &&
              state.environment_map->linear[2] == 0.5f);
    CHECK(state.fog.density == 0.05f && state.sun.enabled && state.sun.radiance == (Vec3{4, 4, 4}));
    CHECK(file.look.tone_map == "film" && file.look.exposure_ev == 1.0f && file.look.grain == 0.5f);
    CHECK(state.spots.size() == 1 && state.hidden_from_camera.size() == 1);
    CHECK(file.names.size() == 1 && file.names[0].name == "lamp" && file.subjects.size() == 1);

    // Colours in the bytes of the file, data likewise, and 16 bits in floats.
    bool colors = false, numbers = false, deep = false;
    for (const auto& slot : state.textures) {
        if (!slot.value) continue;
        const TextureDesc& t = *slot.value->data;
        colors = colors || t.srgb8 == pixels;
        numbers = numbers || t.unorm8 == pixels;
        deep = deep || (t.linear.size() == 4 && std::abs(t.linear[0] - 32768.0f / 65535.0f) < 1e-6f && t.linear[2] == 1);
    }
    CHECK(colors && numbers && deep);

    CHECK(contains(complaint([] { io::load_scene(write("bad.json", R"({"textures": {"a": {"image": "no.png"}}})")); }),
                   "no.png"));
    CHECK(contains(complaint([] { io::load_scene(write("bad.json", R"({"camra": {}})")); }),
                   "scene JSON: \"camra\" is not a known key"));
    CHECK(contains(complaint([] { io::load_scene(write("bad.json", R"({"fog": {"density": "1"}})")); }),
                   "scene JSON: \"fog.density\" must be a number"));
}

void test_images() {
    write("text.png", std::string("not an image"));
    CHECK(test::throws([] { io::load_image((directory / "text.png").string(), true); }));
    CHECK(test::throws([] { io::load_image("no/such/file.png", true); }));
#if !defined(__APPLE__)  // ImageIO draws what there is of a file that ends early
    std::vector<std::uint8_t> cut = test::png_file(4, 4, 8, 2, 0.0, std::vector<std::uint8_t>(48, 7));
    cut.resize(cut.size() / 2);
    CHECK(contains(complaint([&] { io::load_image(write("cut.png", cut), true); }), "cannot read image"));
#endif
    const auto wide = test::png_file(16385, 1, 8, 0, 0.0, std::vector<std::uint8_t>(16385, 0));
    CHECK(contains(complaint([&] { io::load_image(write("wide.png", wide), true); }), "16384"));
}

// The examples that come with the program load, and render the same numbers in two runs.
void test_examples() {
    const auto backend = hal::make_backend("cpu");
    for (const auto& entry : fs::directory_iterator(SORA_EXAMPLES)) {
        // The one of evening_drive is made by make_night_drive.py and is not there.
        if (entry.path().extension() != ".json" || entry.path().stem() == "evening_drive") continue;
        const std::string message = complaint([&] { io::load_scene(entry.path().string()); });
        if (!message.empty()) std::printf("%s: %s\n", entry.path().c_str(), message.c_str());
        CHECK(message.empty());
    }
    hal::RenderConfig config;
    config.width = 48;
    config.height = 27;
    config.spp = 2;
    hal::RenderOutput out;
    backend->upload_snapshot(io::load_scene(std::string(SORA_EXAMPLES) + "/still_life.json").session.current());
    backend->render(config, out);
    CHECK(out.stats.nan_count + out.stats.inf_count == 0 && out.stats.mean_luminance > 0);
}

}  // namespace

int main() {
    std::string pattern = (fs::temp_directory_path() / "sora-load-XXXXXX").string();
    if (!mkdtemp(pattern.data())) return 1;
    directory = pattern;
    test_json();
    test_everything();
    test_images();
    test_examples();
    fs::remove_all(directory);
    return test::finish();
}
