// OBJ and MTL files, images as textures, and scene files.
#include "png_file.hpp"
#include "sora/shared/texture.h"
#include "test_util.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "io/obj.hpp"
#include "io/qoi.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

namespace fs = std::filesystem;
fs::path directory;

std::string write(const std::string& name, const std::string& text) {
    const std::string path = (directory / name).string();
    io::write_text(path, text);
    return path;
}

// Runs f and returns what it complains about.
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

void test_obj() {
    write("lib one.mtl",
          "# materials\n"
          "newmtl red paint\nKd 0.8 0.1 0.05\nKs 0.5 0.5 0.5\nNs 30\nd 0.25\nmap_Kd -s 1 1 1 color.png\n"
          "newmtl pane\nKd 0.2 0.2 0.2\nillum 7\nNi 1.45\nTf 0.9 1 0.9\n"
          "newmtl glow\nKe 3 2 1\nTr 0.0\nPr 0.35\nPm 1\nmap_Kd my color.png\nmap_d mask.png\r\n"
          "newmtl bumpy\nmap_Bump -bm 0.5 my_bumps.png\nnorm directions.png\n");
    const auto file = io::load_obj(write("shapes.obj",
                                         "mtllib lib one.mtl\n"
                                         "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 1.5 0 1.0\n"
                                         "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                                         "vn 0 0 2\nvn 0 0 0\n"
                                         "o first\ng a b\ns off\n"
                                         "usemtl red paint\n"
                                         "f 1/1/1 2/2/1 3/3/1 4/4/1   # a quad\n"
                                         "usemtl pane\n"
                                         "f -5 -4 \\\n -3\n"
                                         "usemtl red paint\n"
                                         "f 4//1 3//1 5//1\n"
                                         "usemtl glow\n"
                                         "f 1/1/2 2/2/1 3/3/1\n"));
    CHECK(file.parts.size() == 3);
    const auto& paint = file.parts[0];
    CHECK(paint.material == "red paint");
    CHECK((paint.mesh.indices == std::vector<std::uint32_t>{0, 1, 2, 0, 2, 3, 4, 5, 6}));
    CHECK(paint.mesh.positions.size() == 7 && paint.mesh.normals.size() == 7 && paint.mesh.uvs.size() == 7);
    CHECK((paint.mesh.positions[6] == Vec3{0.5f, 1.5f, 0}));
    CHECK((paint.mesh.normals[0] == Vec3{0, 0, 1}));  // normalised
    CHECK(paint.mesh.uvs[2].x == 1 && paint.mesh.uvs[2].y == 1 && paint.mesh.uvs[5].x == 0);
    const auto& pane = file.parts[1];
    CHECK(pane.material == "pane" && pane.mesh.normals.empty() && pane.mesh.uvs.empty());
    CHECK((pane.mesh.positions[0] == Vec3{0, 0, 0}) && (pane.mesh.positions[2] == Vec3{1, 1, 0}));
    CHECK(file.parts[2].mesh.normals.empty());  // one of them has no direction

    const auto& red = file.materials.at("red paint");
    CHECK((red.values.base_color == Vec3{0.8f, 0.1f, 0.05f}));
    CHECK(red.values.specular == 0.5f && red.values.opacity == 0.25f && red.values.transmission == 0.0f);
    CHECK(std::abs(red.values.roughness - 0.5f) < 1e-6f);  // (2 / (30 + 2))^(1/4)
    CHECK(fs::path(red.base_color_map) == directory / "color.png");
    const auto& glass = file.materials.at("pane").values;
    CHECK(glass.transmission == 1.0f && glass.opacity == 1.0f && glass.ior == 1.45f);
    CHECK((glass.base_color == Vec3{0.9f, 1, 0.9f}));
    const auto& glow = file.materials.at("glow");
    CHECK((glow.values.emission == Vec3{3, 2, 1}) && glow.values.metallic == 1.0f && glow.values.roughness == 0.35f);
    CHECK(fs::path(glow.base_color_map) == directory / "my color.png");
    CHECK(fs::path(glow.opacity_map) == directory / "mask.png");
    const auto& bumpy = file.materials.at("bumpy");
    CHECK(fs::path(bumpy.bump_map) == directory / "my_bumps.png" && fs::path(bumpy.normal_map) == directory / "directions.png");
    CHECK(bumpy.values.normal_strength == 0.5f && glow.values.normal_strength == 1.0f);

    int n = 0;
    for (const char* bad : {"f 1 2 3\n", "v 0 0 0\nf 1 1 0\n", "v 0 0 0\nf 1 1\n", "v 0 x 0\n", "v 0 0\n", "v 0 0 nan\n",
                            "v 0 0 0\nf 1/1 1/1 1/1\n", "v 0 0 0\nf 1 1 -2\n", "", "v 0 0 0\nf 1a 1 1\n",
                            "mtllib missing.mtl\n"}) {
        const std::string path = write("bad" + std::to_string(n++) + ".obj", bad);
        const bool rejected = test::throws([&] { io::load_obj(path); });
        if (!rejected) std::printf("accepted: %s\n", bad);
        CHECK(rejected);
    }
    CHECK(contains(complaint([&] { io::load_obj((directory / "bad3.obj").string()); }), "bad3.obj:1: not a number: x"));
    CHECK(test::throws([] { io::load_obj("no/such/file.obj"); }));
}

void test_images() {
    const std::vector<std::uint8_t> opaque = {255, 0, 0, 255, 0, 128, 0, 255, 10, 20, 30, 255, 1, 2, 3, 255};
    const std::string png = (directory / "color.png").string();
    io::write_png(png, 2, 2, opaque);
    const auto colors = io::load_image(png, true);
    CHECK(colors.width == 2 && colors.height == 2 && colors.srgb8 == opaque && colors.linear.empty());
    const auto numbers = io::load_image(png, false);
    CHECK(numbers.srgb8.empty() && numbers.linear.empty() && numbers.unorm8 == opaque);  // never in floats on the way

    const std::vector<std::uint8_t> clear = {255, 0, 0, 0, 0, 128, 0, 7};
    const std::string qoi = (directory / "clear.qoi").string();
    io::write_qoi(qoi, 2, 1, clear);
    CHECK(io::load_image(qoi, true).srgb8 == clear);
    // The same pixels as a PNG. The colours of transparent ones matter at the edges of leaves.
    const std::vector<unsigned char> bytes = {
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 1, 8, 6, 0, 0, 0,
        244, 34, 127, 138, 0, 0, 0, 15, 73, 68, 65, 84, 120, 218, 99, 248, 207, 0, 4, 13, 12, 236, 0, 9, 136, 1,
        135, 218, 187, 252, 139, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130};
    std::ofstream(directory / "clear.png", std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    CHECK(io::load_image((directory / "clear.png").string(), true).srgb8 == clear);

    // Radiance HDR without compression: 2 x 1 pixels, (4, 2, 1) and black.
    std::ofstream(directory / "light.hdr", std::ios::binary)
        << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n" << std::string("\x80\x40\x20\x83\0\0\0\0", 8);
    const auto light = io::load_image((directory / "light.hdr").string(), true);
    CHECK(light.width == 2 && light.linear.size() == 8);
    if (light.linear.size() == 8) {
        std::printf("HDR pixel %.4f %.4f %.4f\n", light.linear[0], light.linear[1], light.linear[2]);
        CHECK(std::abs(light.linear[0] - 4) < 0.05f && std::abs(light.linear[1] - 2) < 0.05f &&
              std::abs(light.linear[2] - 1) < 0.05f && light.linear[4] < 1e-3f);
    }
    CHECK(test::throws([] { io::load_image("no/such/file.png", true); }));
    CHECK(test::throws([] { io::load_image(write("text.png", "not an image"), true); }));

    // Names that are no UTF-8, as in an MTL file written in another encoding.
    const std::string foreign = (directory / "\x96\xd8\x96\xda.png").string();
    CHECK(contains(complaint([&] { io::load_image(foreign, true); }), "UTF-8"));
    CHECK(contains(complaint([&] { io::write_png(foreign, 2, 2, opaque); }), "UTF-8"));
    CHECK(contains(complaint([&] { io::load_shot(foreign); }), "UTF-8"));
    CHECK(contains(complaint([&] { io::load_scene(foreign); }), "UTF-8"));

    // Images that are too large are turned away by their header. Behind that of the QOI file there is nothing.
    const std::string row = (directory / "row.png").string();
    io::write_png(row, 16385, 1, std::vector<std::uint8_t>(16385 * 4, 255));
    CHECK(contains(complaint([&] { io::load_image(row, true); }), "16384"));
    const std::string wide = "qoif" + std::string("\0\0\x40\x01\0\0\x40\0\4\0\0\0\0\0\0\0\0\1", 18);
    CHECK(contains(complaint([&] { io::load_image(write("wide.qoi", wide), true); }), "16384"));
}

// Numbers are read as they are in the file, whatever gamma it claims, and colours of transparent pixels survive.
void test_deep_images() {
    const auto read = [](int color_type, double gamma, const std::vector<std::uint16_t>& samples, bool srgb) {
        const int channels = color_type == 0 ? 1 : color_type == 2 ? 3 : color_type == 4 ? 2 : 4;
        const auto width = static_cast<std::uint32_t>(samples.size()) / static_cast<std::uint32_t>(channels);
        const std::vector<std::uint8_t> bytes = test::png_file(width, 1, 16, color_type, gamma, test::big_endian(samples));
        const auto image = io::load_image(write("deep.png", std::string(bytes.begin(), bytes.end())), srgb);
        CHECK(image.width == width && image.linear.size() == std::size_t{width} * 4);
        return image.linear;
    };
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b, float tolerance) {
        bool all = a.size() == b.size();
        for (std::size_t i = 0; all && i < a.size(); ++i) all = std::abs(a[i] - b[i]) <= tolerance;
        if (!all) for (float v : a) std::printf("  %.6f", static_cast<double>(v));
        if (!all) std::printf("\n");
        return all;
    };
    const auto unit = [](int v) { return static_cast<float>(v) / 65535.0f; };
    const float half = unit(32768), little = unit(1000);
    for (double gamma : {1.0, 0.45455, 0.0}) {
        CHECK(same(read(0, gamma, {32768, 1000, 65535}, false),
                   {half, half, half, 1, little, little, little, 1, 1, 1, 1, 1}, 2e-6f));
        CHECK(same(read(2, gamma, {32768, 1000, 65535}, false), {half, little, 1, 1}, 2e-6f));
        CHECK(same(read(4, gamma, {32768, 0, 1000, 32768}, false), {half, half, half, 0, little, little, little, half}, 2e-6f));
        CHECK(same(read(6, gamma, {32768, 1000, 65535, 0, 1000, 32768, 0, 1000}, false),
                   {half, little, 1, 0, little, half, 0, little}, 2e-6f));
    }
    const float decoded = srgb_to_linear(half);
    CHECK(same(read(6, 0.0, {32768, 32768, 65535, 0}, true), {decoded, decoded, 1, 0}, 1e-3f));
}

// C strings end at a NUL, so names with one could be neither looked up nor told apart.
void test_nul_characters() {
    for (const char* text : {R"({"meshes": {"a\u0000b": {"primitive": "box"}}})", R"({"textures": {"\u0000": {"image": "a.png"}}})",
                             R"({"materials": {"a": {}, "a\u0000": {}}})", R"({"camera\u0000": {}})",
                             R"({"materials": {"a": {"rough\u0000ness": 1}}})", R"({"meshes": {"a": {"primitive": "box\u0000"}}})"})
        CHECK(contains(complaint([&] { io::load_scene(write("nul.json", text)); }), "NUL"));
    CHECK(contains(complaint([] { io::load_shot(write("nul.json", R"({"seed\u0000x": 5})")); }), "NUL"));
    CHECK(contains(complaint([] { io::load_lens_profile(write("nul.json", R"({"name": "a\u0000"})")); }), "NUL"));
}

hal::RenderOutput render(hal::RenderBackend& backend, const Snapshot& snapshot) {
    hal::RenderConfig config;
    config.width = 80;
    config.height = 45;
    config.spp = 8;
    hal::RenderOutput out;
    backend.upload_snapshot(snapshot);
    backend.render(config, out);
    CHECK(out.stats.nan_count + out.stats.inf_count == 0 && out.stats.mean_luminance > 0);
    return out;
}

// Every parameter of layers.h by its name, and bump maps that hold heights or directions.
void test_layered_materials() {
    io::write_png((directory / "grey.png").string(), 4, 1, std::vector<std::uint8_t>{0, 0, 0, 255, 50, 50, 50, 255, 100, 100, 100, 255, 50, 50, 50, 255});
    write("bump.mtl", "newmtl heights\nmap_Bump -bm 2 grey.png\nnewmtl directions\nbump color.png\n");
    write("bump.obj", "mtllib bump.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl heights\nf 1 2 3\nusemtl directions\nf 1 2 3\n");
    const auto load = [](const std::string& material) {
        return io::load_scene(write("layers.json", R"({"textures": {"n": {"image": "color.png", "color_space": "linear"}},
            "materials": {"m": )" + material + R"(}, "meshes": {"b": {"obj": "bump.obj"}, "q": {"primitive": "quad"}},
            "instances": [{"mesh": "q", "material": "m"}, {"mesh": "b"}]})"));
    };
    const auto program = load(R"({"normal_texture": "n", "normal_strength": 0.7, "clearcoat": 0.1,
        "clearcoat_roughness": 0.2, "subsurface": 0.3, "subsurface_color": [0.4, 0.5, 0.6], "sheen": 0.7,
        "anisotropy": 0.8, "multiscatter": 0.9, "transmission_roughness": 0.25, "thin": 1})");
    const SceneState& state = *program.session.current().state;
    MaterialDesc m = make_material(vec3(0.8f));
    m.normal_tex = 0;
    m.normal_strength = 0.7f;
    m.clearcoat = 0.1f;
    m.clearcoat_roughness = 0.2f;
    m.subsurface = 0.3f;
    m.subsurface_color = {0.4f, 0.5f, 0.6f};
    m.sheen = 0.7f;
    m.anisotropy = 0.8f;
    m.multiscatter = 0.9f;
    m.transmission_roughness = 0.25f;
    m.thin = 1;
    int found = 0;
    for (const auto& slot : state.materials) {
        if (*slot.value == m) ++found;
        const auto n = slot.value->normal_tex;
        if (slot.value->normal_strength != 2.0f) continue;
        ++found;  // from heights: flat at the lowest point, and rising towards the right behind it
        const auto t = texels(*state.textures[n].value->data);
        CHECK(t[0].color == vec3(0.5f, 0.5f, 1.0f) && t[1].color.x < 0.5f && t[3].color.x > 0.5f);
    }
    CHECK(found == 2 && state.materials.size() == 3);
    CHECK(features(state) == (kFeatureTextures | kFeatureNormalMaps | kFeatureLayers | kFeatureCoating | kFeatureAnisotropy | kFeatureSheets));
    CHECK(contains(complaint([&] { load(R"({"clearcoat": 2})"); }), "clearcoat"));
    CHECK(contains(complaint([&] { load(R"({"thin": 2})"); }), "thin"));
}

// The sun and spots arrive as they are written, and what is left out keeps its default.
void test_sun_and_spots() {
    const auto load = [](const std::string& sun, const std::string& spot) {
        const std::string path = write("sun.json", R"({"sun": )" + sun + R"(, "materials": {"plain": {},
            "lamp": {"emission": 5, "spot": )" + spot + R"(}}, "meshes": {"quad": {"primitive": "quad"}},
            "instances": [{"mesh": "quad", "material": "lamp"}, {"mesh": "quad", "material": "plain"}]})");
        return io::load_scene(path).session.current();
    };
    const auto all = load(R"({"direction": [0, 2, 1], "angular_diameter_deg": 1.5, "radiance": [3, 2, 1]})",
                          R"({"beam_angle_deg": 20, "falloff_angle_deg": 35, "curve": [1, 0.5, 0],
                              "gobo": {"period": 0.25, "open": 0.75, "softness": 0.5, "angle_deg": 30}})");
    CHECK(all.state->sun == (SunDesc{{0, 2, 1}, 1.5f, {3, 2, 1}, true}));
    CHECK(all.state->spots.size() == 1);
    CHECK(all.state->spots.begin()->second == (SpotDesc{20, 35, {1, 0.5f, 0}, 0.25f, 0.75f, 0.5f, 30}));
    CHECK(features(*all.state) == (kFeatureSun | kFeatureSpots));
    const auto little = load(R"({"radiance": 7, "enabled": 0})", R"({"falloff_angle_deg": 50})");
    CHECK(little.state->sun == (SunDesc{.radiance = vec3(7.0f), .enabled = false}));
    CHECK(little.state->spots.begin()->second == (SpotDesc{.beam_angle_deg = 0, .falloff_angle_deg = 50}));
    CHECK(features(*little.state) == kFeatureSpots);
    CHECK(load("{}", R"({"beam_angle_deg": 50})").state->spots.begin()->second ==
          (SpotDesc{.beam_angle_deg = 50, .falloff_angle_deg = 50}));
    CHECK(load("{}", "{}").state->spots.empty());
}

// A file with everything in it gives the same image as the same scene in code.
void test_scene() {
    write("sub/tri.obj", "mtllib tri.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl m\nf 1/1 2/2 3/3\n");
    write("sub/tri.mtl", "newmtl m\nKd 1 1 1\nmap_Kd ../color.png\nmap_d ../mask.png\n");
    io::write_png((directory / "mask.png").string(), 2, 2,
                  std::vector<std::uint8_t>{255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255});
    const std::string path = write("scene.json", R"({
        "camera": {"position": [0, 1, 4], "target": [0, 0.5, 0], "vfov_deg": 45},
        "environment": [0.1, 0.2, 0.3],
        "environment_map": {"image": "light.hdr", "scale": 0.25},
        "fog": {"density": 0.05, "height_falloff": 0.1, "base_height": 0.5, "scatter_albedo": 0.9,
                "inscatter_radiance": [0.1, 0.1, 0.2], "anisotropy_g": 0.3},
        "textures": {"paint": {"image": "color.png"}, "rough": {"image": "clear.qoi", "color_space": "linear"}},
        "materials": {
            "floor": {"base_color": [0.9, 0.8, 0.7], "roughness": 0.9, "metallic": 0.1, "specular": 0.8,
                      "base_color_tex": "paint", "roughness_tex": "rough"},
            "glass": {"base_color": 1, "roughness": 0, "ior": 1.4, "transmission": 0.9, "absorption": [1, 0, 2]},
            "lamp": {"emission": [9, 8, 7], "emission_tex": "paint", "opacity": 0.75, "alpha_cutoff": 0.5}
        },
        "meshes": {
            "tri": {"obj": "sub/tri.obj"},
            "plane": {"positions": [[-3, 0, -3], [-3, 0, 3], [3, 0, 3], [3, 0, -3]], "indices": [0, 1, 2, 0, 2, 3],
                      "normals": [[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]], "uvs": [[0, 1], [0, 0], [1, 0], [1, 1]]},
            "ball": {"primitive": "sphere"}, "quad": {"primitive": "quad"}, "box": {"primitive": "box"}
        },
        "instances": [
            {"mesh": "plane", "material": "floor"},
            {"mesh": "ball", "material": "glass", "transform": {"translate": [1, 0.6, 0], "scale": 0.5},
             "transform_close": {"translate": [1.2, 0.6, 0], "scale": 0.5}},
            {"mesh": "quad", "material": "lamp",
             "transform": {"translate": [0, 2.5, 0], "rotate_deg": [180, 90, 0], "scale": [1, 1, 2]}},
            {"mesh": "tri", "transform": {"columns": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1.5, 0.1, 0]]}},
            {"mesh": "box"}
        ]})");
    const auto loaded = io::load_scene(path);
    const SceneState& state = *loaded.session.current().state;
    CHECK(features(state) == 31u);
    CHECK(state.instances.size() == 5 && state.meshes.size() == 5 && state.camera.vfov_deg == 45.0f);
    CHECK(state.textures.size() == 3);  // the triangle's colours got their alpha from the mask

    SceneSession session;
    SceneDelta d;
    const auto texture = [&](TextureDesc t) {
        const auto h = session.reserve_texture();
        d.set_texture(h, std::move(t));
        return h.index;
    };
    const auto add = [&](Mesh mesh, MaterialDesc material, MotionTransform transform) {
        const auto h = session.reserve_mesh();
        const auto m = session.reserve_material();
        d.set_mesh(h, std::move(mesh)).set_material(m, material);
        d.set_instance(session.reserve_instance(), {h, m, transform, true});
    };
    const auto paint = texture(io::load_image((directory / "color.png").string(), true));
    const auto rough = texture({2, 1, {1, 0, 0, 0, 0, 128 / 255.0f, 0, 7 / 255.0f}, {}});
    auto floor = make_material({0.9f, 0.8f, 0.7f}, 0.9f, 0.1f, 0.8f);
    floor.base_color_tex = paint;
    floor.roughness_tex = rough;
    add({{{-3, 0, -3}, {-3, 0, 3}, {3, 0, 3}, {3, 0, -3}}, std::vector<Vec3>(4, {0, 1, 0}), {0, 1, 2, 0, 2, 3},
         {{0, 1}, {0, 0}, {1, 0}, {1, 1}}}, floor, still(identity()));
    auto glass = make_glass(1.4f, {1, 0, 2});
    glass.transmission = 0.9f;
    add(make_sphere(5), glass, {translation({1, 0.6f, 0}) * scaling(vec3(0.5f)), translation({1.2f, 0.6f, 0}) * scaling(vec3(0.5f))});
    auto lamp = make_material(vec3(0.8f));
    lamp.emission = {9, 8, 7};
    lamp.emission_tex = paint;
    lamp.opacity = 0.75f;
    lamp.alpha_cutoff = 0.5f;
    add(box_mapped(make_quad()), lamp,
        still(translation({0, 2.5f, 0}) * rotation_y(kPi / 2) * rotation_x(kPi) * scaling({1, 1, 2})));
    auto leaf = make_material(vec3(1.0f));
    leaf.alpha_cutoff = 0.5f;
    auto masked = texels(io::load_image((directory / "color.png").string(), true));
    masked[1].alpha = 0.0f;
    TextureDesc both{2, 2, {}, {}};
    for (const Texel& t : masked) both.linear.insert(both.linear.end(), {t.color.x, t.color.y, t.color.z, t.alpha});
    leaf.base_color_tex = texture(both);
    add({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {}, {0, 1, 2}, {{0, 0}, {1, 0}, {0, 1}}}, leaf, still(translation({-1.5f, 0.1f, 0})));
    add(make_box(), make_material(vec3(0.8f)), still(identity()));
    TextureDesc map = io::load_image((directory / "light.hdr").string(), true);
    for (std::size_t i = 0; i < map.linear.size(); ++i)
        if (i % 4 != 3) map.linear[i] *= 0.25f;
    FogDesc fog{};
    fog.density = 0.05f;
    fog.height_falloff = 0.1f;
    fog.base_height = 0.5f;
    fog.scatter_albedo = vec3(0.9f);
    fog.inscatter_radiance = {0.1f, 0.1f, 0.2f};
    fog.anisotropy_g = 0.3f;
    d.set_environment({0.1f, 0.2f, 0.3f}).set_environment_map(map).set_fog(fog);
    d.set_camera({{0, 1, 4}, {0, 0.5f, 0}, {0, 1, 0}, 45.0f});
    const Snapshot coded = session.commit(d);

    for (const char* name : {"metal", "cpu"}) {
        const auto backend = hal::make_backend(name);
        const auto a = render(*backend, loaded.session.current()), b = render(*backend, coded);
        double difference = 0, total = 0;
        for (std::size_t i = 0; i < a.linear.size(); ++i) {
            difference += static_cast<double>(length(a.linear[i] - b.linear[i]));
            total += static_cast<double>(length(b.linear[i]));
        }
        std::printf("%s: file against code, relative difference %.2e\n", name, difference / total);
        CHECK(difference / total < 1e-3);
    }

    int n = 0;
    const auto complains = [&](const std::string& json, const std::string& about) {
        const std::string file = write("bad" + std::to_string(n++) + ".json", json);
        const std::string message = complaint([&] { io::load_scene(file); });
        if (!contains(message, about)) std::printf("%s\n  gave: %s\n", json.c_str(), message.c_str());
        CHECK(contains(message, about));
    };
    complains("[1]", "root must be an object");
    complains("{", "scene JSON");
    complains(R"({"camra": {}})", "\"camra\" is not a known key");
    complains(R"({"materials": {"a": {"base_colour": 1}}})", "\"materials.a.base_colour\" is not a known key");
    complains(R"({"materials": {"a": {"base_color_tex": "x"}}})", "names no texture: x");
    complains(R"({"materials": {"a": {"opacity": 2}}})", "opacity");
    complains(R"({"textures": {"a": {"image": "none.png"}}})", "none.png");
    complains(R"({"meshes": {"a": {}}})", "needs one of");
    complains(R"({"meshes": {"a": {"primitive": "cone"}}})", "must be \"quad\"");
    complains(R"({"meshes": {"a": {"positions": [[0, 0]]}}})", "must be an array of 3 numbers");
    complains(R"({"instances": [{"mesh": "a"}]})", "\"instances[0].mesh\" must name a mesh");
    complains(R"({"fog": {"density": -1}})", "fog density");
    complains(R"({"fog": {"density": true}})", "\"fog.density\" must be a number");
    complains(R"({"materials": {"a": {"ior": 1e50}}})", "\"materials.a.ior\" must be finite");
    complains(R"({"materials": {"a": {"emission": [1, 1e39, 1]}}})", "\"materials.a.emission\" must be finite");
    complains(R"({"materials": {"a": {"ior": -1}}})", "index of refraction");
    complains(R"({"environment_map": {}})", "is needed");
    complains(R"({"sun": {"direction": [0, 0, 0]}})", "the sun needs a direction");
    complains(R"({"sun": {"enabled": 2}})", "\"sun.enabled\" must be 0 or 1");
    complains(R"({"sun": {"size": 2}})", "\"sun.size\" is not a known key");
    complains(R"({"materials": {"a": {"spot": {}}}})", "\"materials.a.spot\" needs an emission");
    complains(R"({"materials": {"a": {"emission": 1, "spot": {"curve": [1]}}}})", "2 to 32 values");
    complains(R"({"materials": {"a": {"emission": 1, "spot": {"gobo": {}}}}})", "\"materials.a.spot.gobo.period\" is missing");
}

void test_example_and_show_scene() {
    const auto metal = hal::make_backend("metal"), cpu = hal::make_backend("cpu");
    for (const Snapshot& s : {io::load_scene(std::string(SORA_EXAMPLES) + "/still_life.json").session.current(),
                              io::load_scene(std::string(SORA_EXAMPLES) + "/sun_and_spots.json").session.current(),
                              make_builtin_scene("cinema_rain").session.current()}) {
        const auto a = render(*metal, s), b = render(*cpu, s);
        double difference = 0, total = 0;
        for (std::size_t i = 0; i < a.linear.size(); ++i) {
            difference += static_cast<double>(length(a.linear[i] - b.linear[i]));
            total += static_cast<double>(length(b.linear[i]));
        }
        std::printf("metal against cpu, relative difference %.2e\n", difference / total);
        CHECK(difference / total < 0.01);
    }
}

}  // namespace

int main() {
    std::string pattern = (fs::temp_directory_path() / "sora-scene-XXXXXX").string();
    if (!mkdtemp(pattern.data())) return 1;
    directory = pattern;
    test_obj();
    test_images();
    test_deep_images();
    test_nul_characters();
    test_sun_and_spots();
    test_scene();
    test_layered_materials();
    test_example_and_show_scene();
    fs::remove_all(directory);
    return test::finish();
}
