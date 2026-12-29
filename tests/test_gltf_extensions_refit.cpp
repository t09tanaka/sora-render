// What a file from elsewhere brings along: extensions of glTF, print LUTs that expect another gamut, and skins with so
// many triangles that their acceleration structures are refitted instead of built.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <optional>

#include <unistd.h>

#include "core/scene_builder.hpp"
#include "glb_arm.hpp"
#include "hal/refit_schedule.hpp"
#include "io/gltf_loader.hpp"
#include "io/scene_file.hpp"
#include "sora/shared/tonemap.h"
#include "test_util.hpp"

using namespace sora;
namespace arm = test::arm;

namespace {

std::filesystem::path directory;

bool close(double a, double b, double tolerance = 1e-5) { return std::abs(a - b) <= tolerance * std::max(1.0, std::abs(b)); }
bool close(Vec3 a, Vec3 b, float tolerance = 1e-5f) { return length(a - b) <= tolerance * std::max(1.0f, length(b)); }

bool warns(const io::GltfScene& gltf, const std::string& about) {
    return std::any_of(gltf.data->warnings.begin(), gltf.data->warnings.end(),
                       [&](const std::string& w) { return w.find(about) != std::string::npos; });
}

double difference(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    double d = 0;
    for (std::size_t i = 0; i < a.linear.size(); ++i) d += static_cast<double>(length(a.linear[i] - b.linear[i]));
    return d / static_cast<double>(a.linear.size());
}

// --- glTF extensions ----------------------------------------------------------------------------------

// Accessors of every file here: a plate of side 2 that faces +z, with its texture coordinates, then the times 0 and 1 and
// what an animation puts there.
struct File {
    std::string materials = "{}", nodes = "{\"mesh\":0}", root;
    std::vector<float> keys = {0, 0, 0, 0, 0, 0};
};
io::GltfScene load(const File& f) {
    arm::Glb g;
    g.add(std::vector<float>{-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0}, 5126, "VEC3", 3);
    g.add(std::vector<float>{0, 1, 1, 1, 1, 0, 0, 0}, 5126, "VEC2", 2);
    g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
    g.add(std::vector<float>{0, 1}, 5126, "SCALAR", 1);
    const bool turns = f.keys.size() == 8;
    g.add(f.keys, 5126, turns ? "VEC4" : "VEC3", turns ? 4 : 3);
    const std::string path = (directory / "file.glb").string();
    arm::write(path, g.finish(f.root + "\"materials\":[" + f.materials + "],\"nodes\":[" + f.nodes +
                              "],\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":1},"
                              "\"indices\":2,\"material\":0}]}]"));
    return io::load_gltf(path);
}
Material material(const std::string& extensions, const std::string& more = "") {
    return *load({.materials = "{" + more + "\"extensions\":{" + extensions + "}}"}).program.session.current().state->materials[0].value;
}

void materials() {
    const Material plain = material("");
    CHECK(plain.clearcoat == 0 && plain.transmission == 0 && plain.sheen == 0 && plain.thin == 0);

    const Material coat = material("\"KHR_materials_clearcoat\":{\"clearcoatFactor\":0.75,\"clearcoatRoughnessFactor\":0.2}");
    CHECK(coat.clearcoat == 0.75f && coat.clearcoat_roughness == 0.2f);
    CHECK(material("\"KHR_materials_clearcoat\":{\"clearcoatFactor\":1}").clearcoat_roughness == 0);  // the default of the file
    CHECK(material("\"KHR_materials_clearcoat\":{\"clearcoatRoughnessFactor\":0.2}") == plain);

    const std::string glass = "\"KHR_materials_transmission\":{\"transmissionFactor\":0.9}";
    const auto pbr = [](const char* metallic, const char* roughness) {
        return std::string("\"pbrMetallicRoughness\":{\"metallicFactor\":") + metallic + ",\"roughnessFactor\":" + roughness + "},";
    };
    const Material pane = material(glass, pbr("0", "0"));
    CHECK(pane.transmission == 0.9f && pane.transmission_roughness == 0 && pane.thin == 1 && is_pane(pane));
    CHECK(material(glass, pbr("0", "0.4")).transmission_roughness == 0.4f);
    CHECK(material(glass, pbr("1", "0")).transmission == 0);  // metal
    CHECK(material(glass + ",\"KHR_materials_volume\":{\"thicknessFactor\":0.1}", pbr("0", "0")).thin == 0);
    CHECK(warns(load({.materials = "{" + pbr("0", "0") + "\"extensions\":{" + glass + "}}"}), "open"));  // a single plate

    // The factor of metals is one unless the file says otherwise, and an image says where there is metal at all.
    io::write_png((directory / "glass.png").string(), 1, 1, std::vector<std::uint8_t>{0, 0, 0, 255});
    for (const char* factor : {"", "\"metallicFactor\":1,", "\"metallicFactor\":0.5,"}) {
        const auto textured = load({.materials = std::string("{\"pbrMetallicRoughness\":{") + factor + "\"roughnessFactor\":0,"
                                                 "\"metallicRoughnessTexture\":{\"index\":0}},\"extensions\":{" + glass + "}}",
                                    .root = "\"images\":[{\"uri\":\"glass.png\"}],\"textures\":[{\"source\":0}],"});
        const Material& window = *textured.program.session.current().state->materials[0].value;
        CHECK(window.transmission == 0.9f && window.transmission_roughness == 0 && window.thin == 1);
        CHECK(warns(textured, "metallicRoughnessTexture does not reach glass"));
    }

    const auto sheen = [](const char* color, const char* roughness) {
        return material(std::string("\"KHR_materials_sheen\":{\"sheenColorFactor\":") + color + ",\"sheenRoughnessFactor\":" + roughness + "}").sheen;
    };
    CHECK(sheen("[0,0,0]", "1") == 0 && sheen("[1,1,1]", "0") == 0);
    CHECK(close(sheen("[0.5,0.5,0.5]", "0.2"), 0.23) && close(sheen("[0.5,0.5,0.5]", "0.8"), 0.5));
    CHECK(sheen("[1,1,1]", "1") == 1);

    const std::string all = "[\"KHR_materials_clearcoat\",\"KHR_materials_transmission\",\"KHR_materials_sheen\","
                            "\"KHR_texture_transform\",\"KHR_lights_punctual\"]";
    CHECK(!warns(load({.root = "\"extensionsRequired\":" + all + ",\"extensionsUsed\":" + all + ","}), "KHR"));
}

void texture_transforms() {
    const std::string images = "\"images\":[{\"uri\":\"image.png\"}],\"textures\":[{\"source\":0}],";
    const auto info = [](const std::string& transform) {
        return "{\"index\":0,\"texCoord\":5,\"extensions\":{\"KHR_texture_transform\":{\"texCoord\":0" + transform + "}}}";
    };
    const auto uvs = [&](const std::string& transform) {
        const auto gltf = load({.materials = "{\"pbrMetallicRoughness\":{\"baseColorTexture\":" + info(transform) + "}}", .root = images});
        CHECK(!warns(gltf, "texture coordinates"));
        return gltf.program.session.current().state->meshes[0].value->data->uvs;
    };
    // The corners in the file, from the lower left one on, are (0, 1), (1, 1), (1, 0) and (0, 0), with v going down.
    const auto same = [](const std::vector<Vec2>& a, const std::vector<Vec2>& b) {
        bool equal = a.size() == b.size();
        for (std::size_t i = 0; equal && i < a.size(); ++i) equal = close(a[i].x, b[i].x) && close(a[i].y, b[i].y);
        return equal;
    };
    CHECK(same(uvs(""), {{0, 0}, {1, 0}, {1, 1}, {0, 1}}));
    CHECK(same(uvs(",\"offset\":[0.25,0.5]"), {{0.25f, -0.5f}, {1.25f, -0.5f}, {1.25f, 0.5f}, {0.25f, 0.5f}}));
    CHECK(same(uvs(",\"scale\":[2,3]"), {{0, -2}, {2, -2}, {2, 1}, {0, 1}}));
    // A quarter turn counter-clockwise on the image takes its u axis to the top: (1, 0) there becomes (0, -1), and the v
    // axis, which goes down, (0, 1) becomes (1, 0). Scaled before, moved after.
    const std::string quarter = ",\"rotation\":1.5707963267948966";
    CHECK(same(uvs(quarter), {{1, 1}, {1, 2}, {0, 2}, {0, 1}}));
    CHECK(same(uvs(quarter + ",\"scale\":[2,3],\"offset\":[0.5,0.25]"),
               {{3.5f, 0.75f}, {3.5f, 2.75f}, {0.5f, 2.75f}, {0.5f, 0.75f}}));

    const auto two = load({.materials = "{\"pbrMetallicRoughness\":{\"baseColorTexture\":" + info("") + "},\"normalTexture\":" +
                                        info(",\"scale\":[2,2]") + "}", .root = images});
    CHECK(warns(two, "must share their texture coordinates"));
}

std::string lights(const std::string& list) { return "\"extensions\":{\"KHR_lights_punctual\":{\"lights\":[" + list + "]}},"; }
std::string light_node(int light, const std::string& more) {
    return "{\"extensions\":{\"KHR_lights_punctual\":{\"light\":" + std::to_string(light) + "}}," + more + "}";
}

constexpr const char* kLambert = "{\"extensions\":{\"KHR_materials_ior\":{\"ior\":1}},"
                                 "\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"roughnessFactor\":1}}";

// Light that a white matte plate reflects at `x` right of its middle.
double reflected(io::GltfScene& gltf, float x, const char* backend_name = "cpu") {
    scene::Camera camera{{x, -8, 40}, {x, 0, 0}, {0, 1, 0}, 0.05f};  // sees a spot of 0.03, past the lights
    gltf.program.session.commit(scene::SceneDelta().set_camera(camera));
    hal::RenderConfig config;
    config.width = config.height = 16;
    config.spp = 64;
    config.max_bounces = 1;
    hal::RenderOutput out;
    auto backend = hal::make_backend(backend_name);
    backend->upload_snapshot(gltf.program.session.current());
    backend->render(config, out);
    CHECK(out.stats.nan_count == 0 && out.stats.inf_count == 0);
    return out.stats.mean_luminance;
}

void punctual_lights() {
    const double pi = static_cast<double>(kPi);
    // Lux on a surface that faces the light, and candela over the square of the distance.
    auto sun = load({.materials = kLambert, .nodes = "{\"mesh\":0}," + light_node(0, "\"scale\":[3,3,3]"),
                     .root = lights("{\"type\":\"directional\",\"intensity\":3}")});
    CHECK(sun.program.session.current().state->sun.enabled && !warns(sun, "environment"));
    CHECK(close(sun.program.session.current().state->sun.direction, vec3(0, 0, 1)));
    CHECK(close(reflected(sun, 0), 3 / pi, 0.01));

    auto point = load({.materials = kLambert, .nodes = "{\"mesh\":0}," + light_node(0, "\"translation\":[0,0,2],\"scale\":[5,1,1]"),
                       .root = lights("{\"type\":\"point\",\"intensity\":20}")});
    CHECK(!warns(point, "environment"));
    CHECK(close(reflected(point, 0), 20 / 4.0 / pi, 0.02));

    // A spot straight above. At the side by the angle a, it is dimmed by cos^3 a and what the extension says about cones.
    const double inner = 0.2, outer = 0.45;
    auto spot = load({.materials = kLambert, .nodes = "{\"mesh\":0}," + light_node(0, "\"translation\":[0,0,2]"),
                      .root = lights("{\"type\":\"spot\",\"intensity\":20,\"spot\":{\"innerConeAngle\":0.2,\"outerConeAngle\":0.45}}")});
    for (const char* name : {"cpu", "metal"})
        for (const double a : {0.0, 0.15, 0.3, 0.36, 0.46}) {
            const double s = std::clamp((std::cos(a) - std::cos(outer)) / (std::cos(inner) - std::cos(outer)), 0.0, 1.0);
            const double expected = 20 / 4.0 / pi * std::pow(std::cos(a), 4) * s * s;
            const double found = reflected(spot, static_cast<float>(2 * std::tan(a)), name);
            std::printf("%-5s spot at %.2f: %.4f, expected %.4f\n", name, a, found, expected);
            CHECK(std::abs(found - expected) < 0.05 * 20 / 4.0 / pi * std::max(s, 0.1));
        }

    // Without light there is none, a second sun is one too many, and what is not known is refused.
    CHECK(warns(load({.nodes = "{\"mesh\":0}," + light_node(0, "\"name\":\"off\""), .root = lights("{\"type\":\"point\",\"intensity\":0}")}),
                "environment"));
    CHECK(warns(load({.nodes = "{\"mesh\":0}," + light_node(0, "\"name\":\"a\"") + "," + light_node(0, "\"name\":\"b\""),
                      .root = lights("{\"type\":\"directional\"}")}), "directional"));
    CHECK(test::throws([] { load({.nodes = "{\"mesh\":0}," + light_node(0, "\"name\":\"a\""), .root = lights("{\"type\":\"laser\"}")}); }));
    CHECK(test::throws([] { load({.nodes = "{\"mesh\":0}," + light_node(1, "\"name\":\"a\""), .root = lights("{\"type\":\"point\"}")}); }));
}

void moving_lights() {
    const auto animation = [](const char* path) {
        return std::string("\"animations\":[{\"samplers\":[{\"input\":3,\"output\":4}],\"channels\":[{\"sampler\":0,\"target\":"
                           "{\"node\":1,\"path\":\"") + path + "\"}}]}],";
    };
    const std::string nodes = "{\"mesh\":0}," + light_node(0, "\"scale\":[7,7,7]");
    auto lamp = load({.nodes = nodes, .root = lights("{\"type\":\"point\"}") + animation("translation"), .keys = {0, 0, 1, 4, 0, 1}});
    const auto moved = lamp.program.session.commit(lamp.evaluate_between(0.25f, 0.75f));
    const auto& transform = moved.state->instances[lamp.data->moving.at(0).handle.index].value->transform;
    CHECK(close(transform.open.t, vec3(1, 0, 1)) && close(transform.close.t, vec3(3, 0, 1)));
    CHECK(close(transform.open.c0, vec3(1, 0, 0)));  // the scale of the node does not make the lamp larger

    const float h = std::sqrt(0.5f);  // a quarter turn about x takes +z to -y
    const File turning{.nodes = nodes, .root = lights("{\"type\":\"directional\"}") + animation("rotation"), .keys = {0, 0, 0, 1, h, 0, 0, h}};
    auto sun = load(turning);
    CHECK(close(sun.program.session.commit(sun.program.evaluate(1.0f)).state->sun.direction, vec3(0, -1, 0)));

    // The sun of a scene file wins, at any time.
    const std::string file = (directory / "sun.json").string();
    io::write_text(file, "{\"gltf\":\"file.glb\",\"sun\":{\"direction\":[1,0,0]}}");
    auto scene = io::load_scene_file(file);
    auto& program = scene.scene.program;
    CHECK(close(program.session.commit(program.evaluate(1.0f)).state->sun.direction, vec3(1, 0, 0)));
    io::write_text(file, "{\"gltf\":\"file.glb\"}");
    scene = io::load_scene_file(file);
    CHECK(close(program.session.commit(program.evaluate(1.0f)).state->sun.direction, vec3(0, -1, 0)));
    CHECK(scene.warnings.size() == 1);  // about the camera, not about the light
}

// Everything at once, with both backends.
void backends_agree_on_extensions() {
    const auto node = [](const char* mesh, const char* rest) { return std::string("{\"mesh\":") + mesh + "," + rest + "},"; };
    arm::Glb g;
    g.add(std::vector<float>{-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0}, 5126, "VEC3", 3);
    g.add(std::vector<float>{0, 1, 1, 1, 1, 0, 0, 0}, 5126, "VEC2", 2);
    g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
    // A closed box for the glass.
    const scene::Mesh box = scene::make_box();
    std::vector<float> corners;
    for (const Vec3 p : box.positions) corners.insert(corners.end(), {p.x, p.y, p.z});
    g.add(corners, 5126, "VEC3", 3);
    g.add(box.indices, 5125, "SCALAR", 1);
    const auto mesh = [](int m) {
        return "{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":1},\"indices\":2,\"material\":" + std::to_string(m) + "}]},";
    };
    const std::string path = (directory / "all.glb").string();
    arm::write(path, g.finish(
        lights("{\"type\":\"directional\",\"intensity\":1.5,\"color\":[1,0.9,0.7]},{\"type\":\"point\",\"intensity\":3},"
               "{\"type\":\"spot\",\"intensity\":12,\"color\":[0.5,0.7,1]}") +
        "\"images\":[{\"uri\":\"image.png\"}],\"textures\":[{\"source\":0}],"
        "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.8,\"znear\":0.1}}],\"materials\":["
        "{\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"roughnessFactor\":0.8,\"baseColorTexture\":{\"index\":0,\"extensions\":"
        "{\"KHR_texture_transform\":{\"scale\":[3,3],\"rotation\":0.5,\"offset\":[0.1,0.2]}}}}},"
        "{\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"baseColorFactor\":[0.6,0.05,0.05,1],\"roughnessFactor\":0.6},\"extensions\":"
        "{\"KHR_materials_clearcoat\":{\"clearcoatFactor\":1,\"clearcoatRoughnessFactor\":0.3}}},"
        "{\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"baseColorFactor\":[0.1,0.1,0.4,1]},\"extensions\":"
        "{\"KHR_materials_sheen\":{\"sheenColorFactor\":[0.9,0.9,0.9],\"sheenRoughnessFactor\":0.5}}},"
        "{\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"baseColorFactor\":[0.8,1,0.9,1],\"roughnessFactor\":0},\"extensions\":"
        "{\"KHR_materials_transmission\":{\"transmissionFactor\":1}}}],"
        "\"meshes\":[" + mesh(0) + mesh(1) + mesh(2) +
        "{\"primitives\":[{\"attributes\":{\"POSITION\":3},\"indices\":4,\"material\":3}]}],\"nodes\":[" +
        node("0", "\"scale\":[4,3,1],\"translation\":[0,0,-1]") +
        node("1", "\"translation\":[-1.2,0,0],\"rotation\":[0,0.3,0,0.95394]") +
        node("2", "\"translation\":[1.2,0,0],\"rotation\":[0,-0.6,0,0.8]") +
        node("3", "\"translation\":[0,-0.4,1.2],\"scale\":[1.2,0.8,0.05]") +
        light_node(0, "\"rotation\":[-0.25,0.2,0,0.947]") + "," + light_node(1, "\"translation\":[0.3,1.2,1.5]") + "," +
        light_node(2, "\"translation\":[-1,1,3]") + ",{\"camera\":0,\"translation\":[0,0,5]}]"));
    const auto gltf = io::load_gltf(path);
    for (const auto& w : gltf.data->warnings) std::printf("  warning: %s\n", w.c_str());
    CHECK(gltf.data->warnings.empty());
    const auto& snapshot = gltf.program.session.current();
    const std::uint32_t features = scene::features(*snapshot.state);
    for (const std::uint32_t bit : {kFeatureTextures, kFeatureLayers, kFeaturePanes, kFeatureSun, kFeatureSpots}) CHECK(features & bit);
    hal::RenderConfig config;
    config.width = 96;
    config.height = 54;
    config.spp = 32;
    config.max_bounces = 5;
    auto cpu = hal::make_backend("cpu"), metal = hal::make_backend("metal");
    cpu->upload_snapshot(snapshot);
    metal->upload_snapshot(snapshot);
    test::compare("glTF extensions, metal vs cpu", 96, 54, test::replicate_backend(*metal, config, 12, 1),
                  test::replicate_backend(*cpu, config, 12, 1001));
}

// --- ARRI Wide Gamut 3 -------------------------------------------------------------------------------

void wide_gamut() {
    // The matrix that ARRI publishes for the way back, to the six digits it has.
    const auto back = [](Vec3 c) {
        return vec3(1.617523f * c.x - 0.537287f * c.y - 0.080237f * c.z, -0.070573f * c.x + 1.334613f * c.y - 0.264040f * c.z,
                    -0.021102f * c.x - 0.226954f * c.y + 1.248056f * c.z);
    };
    for (const Vec3 c : {vec3(1, 0, 0), vec3(0, 1, 0), vec3(0, 0, 1), vec3(0.18f, 0.5f, 3.0f)}) {
        CHECK(close(back(rec709_to_awg3(c)), c, 3e-6f));
        CHECK(std::min({rec709_to_awg3(c).x, rec709_to_awg3(c).y, rec709_to_awg3(c).z}) > 0);
    }
    for (const float grey : {0.0f, 0.18f, 1.0f, 40.0f}) CHECK(close(rec709_to_awg3(vec3(grey)), vec3(grey), 2e-7f));
    CHECK(close(display_transform(kFilmLogAwg3, vec3(0.18f), 1.0f), display_transform(kFilmLog, vec3(0.18f), 1.0f), 1e-6f));

    // Without the option, the code of every channel is that of its own light, to the bit.
    const Vec3 orange = vec3(0.9f, 0.4f, 0.05f);
    CHECK(display_transform(kFilmLog, orange, 2.0f) == vec3(film_log_code(1.8f), film_log_code(0.8f), film_log_code(0.1f)));
    const Vec3 wide = rec709_to_awg3(orange * 2.0f);
    CHECK(display_transform(kFilmLogAwg3, orange, 2.0f) == vec3(film_log_code(wide.x), film_log_code(wide.y), film_log_code(wide.z)));
    CHECK(length(display_transform(kFilmLogAwg3, orange, 2.0f) - display_transform(kFilmLog, orange, 2.0f)) > 0.05f);

    auto program = scene::make_builtin_scene("cornell");
    auto backend = hal::make_backend("metal");
    backend->upload_snapshot(program.session.current());
    hal::RenderConfig config;
    config.width = 160;
    config.height = 90;
    config.spp = 4;
    hal::RenderOutput narrow, broad;
    config.look.film = kFilmLog;
    backend->render(config, narrow);
    config.look.film = kFilmLogAwg3;
    backend->render(config, broad);
    CHECK(difference(narrow, broad) == 0);  // it is about the display only
    int worst = 0, change = 0;
    for (std::size_t i = 0; i < broad.linear.size(); ++i) {
        const Vec3 d = display_transform(kFilmLogAwg3, broad.linear[i], 1.0f);
        const float expected[] = {d.x, d.y, d.z};
        for (std::size_t c = 0; c < 3; ++c) {
            worst = std::max(worst, std::abs(int{broad.rgba8[i * 4 + c]} - static_cast<int>(quantize_unorm8(expected[c]))));
            change = std::max(change, std::abs(int{broad.rgba8[i * 4 + c]} - int{narrow.rgba8[i * 4 + c]}));
        }
    }
    CHECK(worst <= 1 && change > 10);
    config.look.film = kFilmStandard + 1;
    CHECK(test::throws([&] { backend->render(config, broad); }));
}

// --- Refitting ---------------------------------------------------------------------------------------

// A tube along +y of height 2, with 2 * sides * rings triangles.
scene::Mesh tube(std::uint32_t sides, std::uint32_t rings) {
    scene::Mesh m;
    for (std::uint32_t r = 0; r <= rings; ++r)
        for (std::uint32_t s = 0; s < sides; ++s) {
            const float a = 2 * kPi * static_cast<float>(s) / static_cast<float>(sides), y = 2.0f * static_cast<float>(r) / static_cast<float>(rings);
            const float radius = 0.3f + 0.02f * std::sin(9 * a) * std::sin(40 * y);
            m.positions.push_back(vec3(radius * std::cos(a), y, radius * std::sin(a)));
        }
    for (std::uint32_t r = 0; r < rings; ++r)
        for (std::uint32_t s = 0; s < sides; ++s) {
            const std::uint32_t a = r * sides + s, b = r * sides + (s + 1) % sides;
            m.indices.insert(m.indices.end(), {a, a + sides, b + sides, a, b + sides, b});
        }
    return m;
}
std::vector<Vec3> bent(const scene::Mesh& m, float angle, float from = 0.8f) {
    std::vector<Vec3> points = m.positions;
    const float c = std::cos(angle), s = std::sin(angle);
    for (Vec3& p : points) {
        const float w = std::clamp((p.y - from) / 0.4f, 0.0f, 1.0f);
        p = lerp(p, vec3(c * p.x - s * (p.y - 1), s * p.x + c * (p.y - 1) + 1, p.z), w);
    }
    return points;
}
// Every triangle on its own, so that they can fly apart.
scene::Mesh loose(const scene::Mesh& m) {
    scene::Mesh out;
    for (const std::uint32_t v : m.indices) {
        out.indices.push_back(static_cast<std::uint32_t>(out.indices.size()));
        out.positions.push_back(m.positions[v]);
    }
    return out;
}
std::vector<Vec3> burst(const scene::Mesh& m, float distance) {
    std::vector<Vec3> points = m.positions;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto t = static_cast<float>(i / 3);
        points[i] = points[i] + vec3(std::sin(t * 12.9898f), std::sin(t * 78.233f), std::sin(t * 37.719f)) * distance;
    }
    return points;
}

void proxies() {
    const scene::Mesh mesh = tube(120, 100);
    const hal::RefitProxy proxy(mesh);
    const auto slowdown = [&](auto&& change) {
        std::vector<Vec3> points = mesh.positions;
        for (Vec3& p : points) p = change(p);
        return proxy.slowdown(points);
    };
    CHECK(proxy.slowdown(mesh.positions) == 1.0);
    CHECK(close(slowdown([](Vec3 p) { return p * 3.0f + vec3(5, 1, 2); }), 1.0, 1e-3));
    // On the GPU, these take 13% and 8% longer with a mesh like this one.
    const double turned = slowdown([](Vec3 p) { return vec3(0.70710678f * (p.x - p.y), 0.70710678f * (p.x + p.y), p.z); });
    const double curved = proxy.slowdown(bent(mesh, 0.8f));
    std::printf("slowdown: turned %.3f, bent %.3f\n", turned, curved);
    CHECK(turned > 1.05 && turned < 1.4 && curved > 1.03 && curved < 1.3);
    const scene::Mesh pieces = loose(mesh);
    const hal::RefitProxy fragile(pieces);
    double last = 1.0;
    for (const float distance : {0.05f, 0.2f, 1.0f}) {
        const double now = fragile.slowdown(burst(pieces, distance));
        CHECK(now > 2.0 * last);
        last = now;
    }
    // Neither the smallest meshes nor those without any surface may do harm.
    const hal::RefitProxy single(scene::Mesh{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {}, {0, 1, 2}});
    CHECK(close(single.slowdown({{0, 0, 1}, {1, 0, 1}, {0, 1, 1}}), 1.0));
    const std::vector<Vec3> dot(3, vec3(0.0f));
    CHECK(single.slowdown(dot) >= 1.0);
    const hal::RefitProxy nothing(scene::Mesh{dot, {}, {0, 1, 2}});
    CHECK(nothing.slowdown(dot) == 1.0 && nothing.slowdown({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}) > 1e6);

    // Rebuilds come once the time lost since the last one adds up to what they cost.
    CHECK(hal::refit_excess_ms(INFINITY, 0) == 0.0 && hal::refit_excess_ms(1.0, 1u << 30) == 0.0);
    double sum = 0.0;
    int steps = 0;
    for (; !hal::rebuild_is_due(sum, 100000); ++steps) sum += hal::refit_excess_ms(1.05, 2'000'000);
    CHECK(steps >= 10 && steps <= 20);
    CHECK(hal::rebuild_is_due(3.0, 100000) && !hal::rebuild_is_due(3.0, 500000));
}

struct Deforming {
    scene::Builder builder;
    scene::Handle<scene::Mesh> mesh;
    scene::Program program;

    explicit Deforming(const scene::Mesh& m) {
        mesh = builder.mesh(m);
        builder.instance(mesh, builder.material(scene::make_material({0.8f, 0.4f, 0.3f})), scene::identity());
        const auto lamp = builder.mesh({{{-1, 4, 1}, {-1, 4, -1}, {1, 4, -1}, {1, 4, 1}}, {}, {0, 1, 2, 0, 2, 3}});
        builder.instance(lamp, builder.material(scene::make_emitter(vec3(12.0f))), scene::identity());
        builder.delta.set_environment(vec3(0.3f)).set_camera({{0, 1.2f, 5}, {0, 1, 0}, {0, 1, 0}, 40.0f});
        program = builder.finish();
    }
};

hal::RenderConfig small() {
    hal::RenderConfig config;
    config.width = 96;
    config.height = 54;
    config.spp = 16;
    config.max_bounces = 3;
    return config;
}

// Whatever it was refitted from, a structure finds what a new one finds.
void refits_draw_the_same() {
    const scene::Mesh mesh = tube(60, 60), pieces = loose(mesh);
    const hal::RenderConfig config = small();
    for (const bool explodes : {false, true}) {
        Deforming scene(explodes ? pieces : mesh);
        auto backend = hal::make_backend("metal");
        hal::RenderOutput image, expected;
        CHECK(backend->upload_snapshot(scene.program.session.current()).blas_builds == 2);
        backend->render(config, image);
        std::uint32_t builds = 0, refits = 0;
        for (int k = 1; k <= 8; ++k) {
            const float t = 0.15f * static_cast<float>(k);
            const auto snapshot = scene.program.session.commit(
                scene::SceneDelta().set_points(scene.mesh, explodes ? burst(pieces, t) : bent(mesh, t)));
            const auto stats = backend->upload_snapshot(snapshot);
            CHECK(stats.blas_builds + stats.blas_refits == 1 && stats.tlas_builds == 1);
            if (k == 1) CHECK(stats.blas_builds == 1);  // the first one that can be refitted
            builds += stats.blas_builds;
            refits += stats.blas_refits;
            backend->render(config, image);
            auto fresh = hal::make_backend("metal");
            fresh->upload_snapshot(snapshot);
            fresh->render(config, expected);
            CHECK(difference(image, expected) < 1e-6);
        }
        std::printf("%s: %u builds, %u refits\n", explodes ? "burst" : "bend", builds, refits);
        CHECK(explodes ? builds > 1 : builds == 1 && refits == 7);
        // Another topology starts over, without the flag.
        const auto other = scene.program.session.commit(scene::SceneDelta().set_mesh(scene.mesh, tube(30, 30)));
        CHECK(backend->upload_snapshot(other).blas_builds == 1);
    }
}

void refits_are_faster() {
    const scene::Mesh mesh = tube(250, 200);  // 100,000 triangles
    Deforming scene(mesh);
    double build = INFINITY, refit = INFINITY;
    auto backend = hal::make_backend("metal");
    backend->upload_snapshot(scene.program.session.current());
    for (int k = 1; k <= 6; ++k) {
        const auto snapshot =
            scene.program.session.commit(scene::SceneDelta().set_points(scene.mesh, bent(mesh, 0.02f * static_cast<float>(k))));
        const auto stats = backend->upload_snapshot(snapshot);
        if (stats.blas_refits == 1) refit = std::min(refit, stats.blas_ms);
        build = std::min(build, hal::make_backend("metal")->upload_snapshot(snapshot).blas_ms);
    }
    std::printf("100,000 triangles: %.2f ms to build, %.2f ms to refit\n", build, refit);
    CHECK(refit < 0.6 * build);
}

// With a mesh that deforms, the shutter interval begins with its middle, where the one rebuild that it may need is made.
void intervals_begin_in_the_middle() {
    const scene::Mesh mesh = tube(60, 60);
    Deforming scene(mesh);
    auto metal = hal::make_backend("metal"), cpu = hal::make_backend("cpu");
    hal::RenderConfig config = small();
    hal::RenderOutput out;
    for (const auto& [steps, first] : {std::pair{8u, 3u}, {7u, 3u}, {2u, 0u}, {1u, 0u}}) {
        std::vector<float> order;
        metal->upload_snapshot(scene.program.session.current());
        hal::render_in_steps(*metal, scene.program.session, config, steps, [&](float from, float to) {
            order.push_back(from);
            return scene::SceneDelta().set_points(scene.mesh, bent(mesh, 0.3f * (from + to)));
        }, out, hal::PartOrder::kMiddleFirst);
        CHECK(order.size() == steps && close(order[0], static_cast<float>(first) / static_cast<float>(steps), 0.1));
        CHECK(std::is_sorted(order.begin() + 1, order.end()));
    }
    const auto part = [&](float from, float to) {
        return scene::SceneDelta().set_points(scene.mesh, bent(mesh, 0.3f * (from + to)));
    };
    const auto again = hal::render_in_steps(*metal, scene.program.session, config, 8, part, out, hal::PartOrder::kMiddleFirst);
    CHECK(again.blas_builds + again.blas_refits == 8 && again.blas_builds <= 1);
    config.spp = 32;
    const auto frames = [&](hal::RenderBackend& backend, int first_seed) {
        return test::replicate(10, [&](int i) {
            config.seed = static_cast<std::uint32_t>(first_seed + i);
            hal::render_in_steps(backend, scene.program.session, config, 8, part, out, hal::PartOrder::kMiddleFirst);
            return test::to_image(out);
        });
    };
    cpu->upload_snapshot(scene.program.session.current());
    test::compare("bending while the shutter is open, metal vs cpu", 96, 54, frames(*metal, 1), frames(*cpu, 1001));
}

// A tube on one joint whose scale is animated with a spline, as exporters write it. Its three keys are 1, `last` and 1.
io::GltfScene breathing(const scene::Mesh& mesh, float last) {
    arm::Glb g;
    std::vector<float> points, uvs, weights;
    for (const Vec3 p : mesh.positions) {
        points.insert(points.end(), {p.x, p.y, p.z});
        uvs.insert(uvs.end(), {p.x, p.y});
        weights.insert(weights.end(), {1, 0, 0, 0});
    }
    const auto n = [](int v) { return std::to_string(v); };
    const int position = g.add(points, 5126, "VEC3", 3), uv = g.add(uvs, 5126, "VEC2", 2),
              joint = g.add(std::vector<std::uint8_t>(mesh.positions.size() * 4, 0), 5121, "VEC4", 4),
              weight = g.add(weights, 5126, "VEC4", 4), index = g.add(mesh.indices, 5125, "SCALAR", 1),
              times = g.add(std::vector<float>{0, 1, 2}, 5126, "SCALAR", 1),
              scales = g.add(std::vector<float>{0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, last, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0},
                             5126, "VEC3", 3);
    const std::string path = (directory / "breathing.glb").string();
    arm::write(path, g.finish(
        "\"nodes\":[{},{\"mesh\":0,\"skin\":0},{\"camera\":0,\"translation\":[0,1,5]}],\"skins\":[{\"joints\":[0]}],"
        "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.7,\"znear\":0.1}}],\"materials\":[{\"emissiveFactor\":[1,1,1]}],"
        "\"meshes\":[{\"primitives\":[{\"material\":0,\"attributes\":{\"POSITION\":" + n(position) + ",\"TEXCOORD_0\":" + n(uv) +
        ",\"JOINTS_0\":" + n(joint) + ",\"WEIGHTS_0\":" + n(weight) + "},\"indices\":" + n(index) + "}]}],"
        "\"animations\":[{\"samplers\":[{\"input\":" + n(times) + ",\"output\":" + n(scales) + ",\"interpolation\":\"CUBICSPLINE\"}],"
        "\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"scale\"}}]}]"));
    return io::load_gltf(path);
}

// A skin that might be turned inside out is refitted like any other as long as it is not, and the memory for both is known
// before. A spline that stays above zero turns nothing.
void skins_that_may_turn() {
    const scene::Mesh mesh = tube(250, 200);
    for (const float last : {1.5f, -1.0f}) {
        auto gltf = breathing(mesh, last);
        auto& session = gltf.program.session;
        auto backend = hal::make_backend("metal");
        const hal::RenderConfig config = small();
        const hal::MemoryDemand demand = io::memory_demand(gltf);
        CHECK(demand.deforming_meshes.size() == 1 && demand.turning_meshes.size() == (last < 0 ? 1u : 0u));
        const auto estimate = backend->estimate_memory(config, *session.current().state, demand);
        hal::RenderOutput out;
        backend->upload_snapshot(session.current());
        backend->render(config, out);
        std::uint32_t builds = 0, refits = 0;
        std::uint64_t indices = 0;
        for (int k = 1; k <= 12; ++k) {
            const auto stats = backend->upload_snapshot(session.commit(gltf.program.evaluate(static_cast<float>(k) / 12)));
            builds += stats.blas_builds;
            refits += stats.blas_refits;
            indices += stats.index_bytes;
            backend->render(config, out);
        }
        const double ratio = static_cast<double>(estimate->total()) / static_cast<double>(out.stats.peak_gpu_bytes);
        std::printf("scale to %.1f: %u builds, %u refits, estimate %.1f MiB, %.3f of the peak\n", static_cast<double>(last), builds, refits,
                    static_cast<double>(estimate->total()) / 1048576.0, ratio);
        const std::size_t once = mesh.indices.size() * sizeof(std::uint32_t);
        CHECK(refits > builds && indices == (last < 0 ? once : 0));
        CHECK(ratio > 0.98 && ratio < 1.1);
    }
}

// Refits keep to the budget as well, and one that does not get its memory leaves the picture as it was.
void refused_updates_change_nothing() {
    const scene::Mesh mesh = tube(250, 200);
    Deforming scene(mesh), large(tube(600, 500));
    const char* before = std::getenv("SORA_MAX_GPU_MIB");
    const std::string saved = before ? before : "";
    setenv("SORA_MAX_GPU_MIB", "256", 1);
    auto backend = hal::make_backend("metal");
    if (before) setenv("SORA_MAX_GPU_MIB", saved.c_str(), 1);
    else unsetenv("SORA_MAX_GPU_MIB");
    const hal::RenderConfig config = small();
    hal::RenderOutput image, expected;
    const auto bend = [&](float angle) {
        return scene.program.session.commit(scene::SceneDelta().set_points(scene.mesh, bent(mesh, angle)));
    };
    backend->upload_snapshot(scene.program.session.current());
    backend->upload_snapshot(bend(0.2f));
    CHECK(backend->upload_snapshot(bend(0.3f)).blas_refits == 1);
    backend->render(config, expected);
    {
        // Another backend, whose memory counts as well, takes all that is left.
        std::vector<std::unique_ptr<hal::RenderBackend>> others;
        std::string message;
        for (int i = 0; i < 16 && message.empty(); ++i) {
            others.push_back(hal::make_backend("metal"));
            others.back()->upload_snapshot(large.program.session.current());
            try {
                backend->upload_snapshot(bend(0.4f + 0.05f * static_cast<float>(i)));
                backend->render(config, expected);
            } catch (const std::runtime_error& e) {
                message = e.what();
            }
        }
        std::printf("refused: %s\n", message.c_str());
        CHECK(message.find("budget") != std::string::npos);
    }
    backend->render(config, image);
    CHECK(difference(image, expected) == 0);
    CHECK(backend->upload_snapshot(bend(0.5f)).tlas_builds == 1);  // and it goes on
}

}  // namespace

// Every part, or only those that are named.
int main(int argc, char** argv) {
    directory = std::filesystem::temp_directory_path() / ("sora_extensions_" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    io::write_png((directory / "image.png").string(), 2, 2,
                  std::vector<std::uint8_t>{255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255});
    // The memory comes first: what the driver takes for itself grows by up to 16 MiB with what a process has drawn.
    const std::pair<std::string, void (*)()> parts[] = {
        {"turning", skins_that_may_turn},
        {"materials", materials}, {"transforms", texture_transforms}, {"lights", punctual_lights}, {"moving", moving_lights},
        {"backends", backends_agree_on_extensions}, {"gamut", wide_gamut}, {"proxies", proxies}, {"same", refits_draw_the_same},
        {"faster", refits_are_faster}, {"intervals", intervals_begin_in_the_middle}, {"refused", refused_updates_change_nothing},
    };
    for (const auto& [name, run] : parts)
        if (argc == 1 || std::find(argv + 1, argv + argc, name) != argv + argc) run();
    std::filesystem::remove_all(directory);
    return test::finish();
}
