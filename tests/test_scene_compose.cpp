// A glTF file inside a scene file: who decides about materials, light and the camera, at every time, and both backends
// drawing the same.
#include <algorithm>
#include <filesystem>
#include <functional>

#include <unistd.h>

#include "glb_arm.hpp"
#include "io/scene_file.hpp"
#include "test_util.hpp"

using namespace sora;
namespace arm = test::arm;

namespace {

std::filesystem::path directory;
constexpr float kSeconds = 1.0f;

// A floor, a plate that turns over by way of a negative scale, a skinned strip that bends and a camera that moves. There
// is no light in it. The strip and the floor have names of their own, two materials share one, and one has none.
void write_model() {
    arm::Glb g;
    const auto n = [](int v) { return std::to_string(v); };
    const int square = g.add(std::vector<float>{-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0}, 5126, "VEC3", 3);
    const int index = g.add(std::vector<std::uint16_t>{0, 1, 2, 0, 2, 3}, 5123, "SCALAR", 1);
    const int joints = g.add(std::vector<std::uint8_t>{0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, 5121, "VEC4", 4);
    const int weights = g.add(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, 5126, "VEC4", 4);
    const int times = g.add(std::vector<float>{0, kSeconds}, 5126, "SCALAR", 1);
    const int flip = g.add(std::vector<float>{0.5f, 1, 1, -0.5f, 1, 1}, 5126, "VEC3", 3);
    const int lean = g.add(std::vector<float>{0, 0, 0, 0.4f, 0, 0.3f}, 5126, "VEC3", 3);
    const int dolly = g.add(std::vector<float>{0, 1, 5, 1, 1, 5}, 5126, "VEC3", 3);
    const auto primitive = [&](int material, const std::string& more = "") {
        return "{\"primitives\":[{\"attributes\":{\"POSITION\":" + n(square) + more + "},\"indices\":" + n(index) +
               ",\"material\":" + n(material) + "}]}";
    };
    const auto matte = [](const std::string& name, const std::string& color) {
        return "{" + (name.empty() ? "" : "\"name\":\"" + name + "\",") + "\"pbrMetallicRoughness\":{\"baseColorFactor\":[" +
               color + ",1],\"metallicFactor\":0,\"roughnessFactor\":0.9}}";
    };
    arm::write((directory / "model.glb").string(), g.finish(
        "\"materials\":[" + matte("ground", "0.5,0.5,0.5") + "," + matte("paint", "0.7,0.1,0.1") + "," +
        matte("cloth", "0.1,0.1,0.7") + "," + matte("paint", "0.6,0.1,0.1") + "," + matte("", "0.2,0.2,0.2") + "],"
        "\"meshes\":[" + primitive(0) + "," + primitive(1) + "," +
        primitive(2, ",\"JOINTS_0\":" + n(joints) + ",\"WEIGHTS_0\":" + n(weights)) + "," + primitive(3) + "," + primitive(4) + "],"
        "\"skins\":[{\"joints\":[3,4]}],"
        "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":0.7,\"znear\":0.1}}],"
        "\"nodes\":[{\"mesh\":0,\"rotation\":[-0.7071068,0,0,0.7071068],\"scale\":[4,4,1],\"translation\":[0,0,2]},"
        "{\"mesh\":1,\"translation\":[-0.8,0,0]},{\"mesh\":2,\"skin\":0},"
        "{\"translation\":[1,0,0]},{\"translation\":[1,0,0]},"  // the joints
        "{\"camera\":0,\"translation\":[0,1,5]},{\"mesh\":3,\"translation\":[-3,0,-1]},{\"mesh\":4,\"translation\":[3.5,0,-1]}],"
        "\"animations\":[{\"samplers\":[{\"input\":" + n(times) + ",\"output\":" + n(flip) + "},{\"input\":" + n(times) +
        ",\"output\":" + n(lean) + "},{\"input\":" + n(times) + ",\"output\":" + n(dolly) + "}],\"channels\":["
        "{\"sampler\":0,\"target\":{\"node\":1,\"path\":\"scale\"}},"
        "{\"sampler\":1,\"target\":{\"node\":4,\"path\":\"translation\"}},"
        "{\"sampler\":2,\"target\":{\"node\":5,\"path\":\"translation\"}}]}]"));
}

io::SceneFile compose(const std::string& members) {
    const std::string path = (directory / "scene.json").string();
    io::write_text(path, "{" + members + "}");
    return io::load_scene_file(path);
}
std::string complaint(const std::string& members) {
    try {
        compose(members);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const std::string kFile = "\"gltf\":\"model.glb\"";
const std::string kPaint = "\"base_color\":[0.05,0.6,0.1],\"clearcoat\":0.5";

const scene::MaterialDesc& material_of(const scene::SceneState& state, std::size_t instance) {
    return *state.materials[state.instances[instance].value->material.index].value;
}

void changed_materials_last() {
    // Both ways of writing it, and a lamp made of what was cloth.
    const std::string lamp = "\"cloth\":{\"emission\":[2,3,4],\"spot\":{\"beam_angle_deg\":60}}";
    for (const std::string& members :
         {"\"gltf\":{\"path\":\"model.glb\",\"material_overrides\":{\"paint\":{" + kPaint + "}," + lamp + "}}",
          kFile + ",\"materials\":{\"paint\":{" + kPaint + "}," + lamp + "}",
          "\"gltf\":{\"path\":\"model.glb\",\"material_overrides\":{" + lamp + "}},\"materials\":{\"paint\":{" + kPaint + "}}"}) {
        io::SceneFile file = compose(members);
        CHECK(file.warnings.empty() && file.scene.data->skinned.size() == 1 && file.scene.data->moving.size() == 1);
        CHECK(file.scene.data->moving[0].sides);  // the kind of node whose whole instance is set anew
        scene::SceneSession& session = file.scene.program.session;
        const auto check = [&] {
            const scene::SceneState& state = *session.current().state;
            for (const std::size_t paint : {1, 3}) {  // instances in the order of the nodes; both materials of that name
                CHECK((material_of(state, paint).base_color == Vec3{0.05f, 0.6f, 0.1f}) && material_of(state, paint).clearcoat == 0.5f);
                CHECK(material_of(state, paint).roughness == 0.9f);  // of the file, since nobody mentioned it
            }
            CHECK((material_of(state, 2).emission == Vec3{2, 3, 4}) && (material_of(state, 2).base_color == Vec3{0.1f, 0.1f, 0.7f}));
            CHECK(state.spots.size() == 1 && state.spots.begin()->first == state.instances[2].value->material.index);
            CHECK((material_of(state, 0).base_color == Vec3{0.5f, 0.5f, 0.5f}));
            CHECK(state.environment == vec3(0.0f));
        };
        check();
        const Vec3 rest = session.current().state->meshes[file.scene.data->skinned[0].handle.index].value->data->positions[2];
        const auto side = [&] { return session.current().state->instances[1].value->mesh.index; };
        const auto first_side = side();
        for (float t = 0; t <= 24; ++t) {
            session.commit(file.scene.program.evaluate(t / 24));
            check();
            const std::vector<float> cuts = file.scene.shutter_cuts(t / 24, (t + 0.5f) / 24, 8);
            for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
                session.commit(file.scene.evaluate_between((t + 0.5f * cuts[k]) / 24, (t + 0.5f * cuts[k + 1]) / 24));
                check();
            }
        }
        CHECK(side() != first_side);  // and it did turn over
        CHECK(!(session.current().state->meshes[file.scene.data->skinned[0].handle.index].value->data->positions[2] == rest));
    }
}

void light_is_what_the_scene_says() {
    const auto environment = [](const std::string& members) {
        io::SceneFile file = compose(kFile + members);
        auto& session = file.scene.program.session;
        const Vec3 first = session.current().state->environment;
        const Vec3 later = session.commit(file.scene.program.evaluate(kSeconds)).state->environment;
        CHECK(first == later);
        const bool warned = std::any_of(file.warnings.begin(), file.warnings.end(),
                                        [](const std::string& w) { return contains(w, "uniform environment"); });
        CHECK(warned == (first == vec3(0.8f)));
        return first;
    };
    const std::string lamp = ",\"materials\":{\"lamp\":{\"emission\":5}},\"meshes\":{\"q\":{\"primitive\":\"quad\"}}";
    CHECK(environment("") == vec3(0.8f));
    CHECK(environment(",\"fog\":{\"density\":0.1}") == vec3(0.8f));
    CHECK(environment(lamp) == vec3(0.8f));  // nothing is made of it
    CHECK(environment(lamp + ",\"instances\":[{\"mesh\":\"q\",\"material\":\"lamp\"}]") == vec3(0.0f));
    CHECK(environment(",\"materials\":{\"cloth\":{\"emission\":5}}") == vec3(0.0f));
    CHECK(environment(",\"sun\":{\"direction\":[0,1,0]}") == vec3(0.0f));
    CHECK(environment(",\"environment_map\":{\"sky\":{}}") == vec3(0.0f));
    CHECK(environment(",\"environment\":[0,0,0]") == vec3(0.0f));
    CHECK((environment(",\"environment\":[0.1,0.2,0.3]") == Vec3{0.1f, 0.2f, 0.3f}));
    // By itself the file is lit as ever.
    CHECK(io::load_gltf((directory / "model.glb").string()).program.session.current().state->environment == vec3(0.8f));
}

void one_camera_wins() {
    io::SceneFile own = compose(kFile + ",\"camera\":{\"position\":[0,3,7],\"target\":[0,0.5,0],\"vfov_deg\":30,\"f_stop\":2}");
    io::SceneFile files = compose(kFile);
    CHECK(own.own_camera && !files.own_camera);
    for (float t : {0.0f, 0.5f, kSeconds}) {
        const auto a = own.scene.program.session.commit(own.scene.evaluate_between(t, t + 0.01f)).state->camera;
        CHECK((a.position == Vec3{0, 3, 7}) && a.vfov_deg == 30.0f && a.f_stop == 2.0f && !a.end);
        const auto b = files.scene.program.session.commit(files.scene.program.evaluate(t)).state->camera;
        CHECK(length(b.position - Vec3{t, 1, 5}) < 1e-5f && std::abs(b.vfov_deg - 0.7f * 180 / kPi) < 1e-3f);
    }
    // Half a camera is not completed by defaults.
    CHECK(contains(complaint(kFile + ",\"camera\":{\"f_stop\":2}"), "camera.position"));
    CHECK(contains(complaint(kFile + ",\"camera\":{\"position\":[0,0,5]}"), "camera.target"));
    CHECK(complaint("\"camera\":{\"f_stop\":2}").empty());  // as before without a glTF file
}

void mistakes_are_named() {
    const auto with = [](const std::string& overrides) {
        return complaint("\"gltf\":{\"path\":\"model.glb\",\"material_overrides\":{" + overrides + "}}");
    };
    const std::string unknown = with("\"pant\":{}");
    CHECK(contains(unknown, "pant") && contains(unknown, "ground, paint, cloth, paint"));
    CHECK(contains(with("\"paint\":{\"shine\":1}"), "shine"));
    CHECK(contains(with("\"paint\":1"), "paint"));
    CHECK(contains(complaint("\"gltf\":{\"path\":\"model.glb\",\"material_overrides\":{\"paint\":{}}},\"materials\":{\"paint\":{}}"), "as well"));
    CHECK(contains(complaint("\"gltf\":{}"), "gltf.path"));
    CHECK(contains(complaint("\"gltf\":{\"path\":\"model.glb\",\"frame\":1}"), "gltf.frame"));
    CHECK(contains(complaint("\"gltf\":\"none.glb\""), "none.glb"));
    CHECK(contains(complaint("\"gltf\":3"), "gltf"));
    // A material that nobody uses may be a misspelt one. Without a glTF file it cannot be.
    const auto warnings = compose(kFile + ",\"materials\":{\"pant\":{}}").warnings;
    CHECK(std::any_of(warnings.begin(), warnings.end(), [](const std::string& w) { return contains(w, "pant"); }));
    CHECK(compose("\"materials\":{\"pant\":{}}").warnings.empty());
}

void textures_can_be_taken_away() {
    io::write_png((directory / "red.png").string(), 1, 1, std::vector<std::uint8_t>{255, 0, 0, 255});
    const std::string head = kFile + ",\"textures\":{\"red\":{\"image\":\"red.png\"}},\"materials\":{\"paint\":{\"base_color_tex\":";
    CHECK(material_of(*compose(head + "\"red\"}}").scene.program.session.current().state, 1).base_color_tex != kNoTexture);
    CHECK(material_of(*compose(head + "null}}").scene.program.session.current().state, 1).base_color_tex == kNoTexture);
}

// Sun, fog, a spot and changed materials, at the first and at a later frame, with the shutter open.
void backends_agree() {
    const std::string scene =
        "\"gltf\":{\"path\":\"model.glb\",\"material_overrides\":{\"paint\":{\"base_color\":[0.02,0.7,0.05]}}},"
        "\"environment\":[0.02,0.03,0.05],\"sun\":{\"direction\":[-0.5,1,0.8],\"radiance\":[40000,36000,30000]},"
        "\"fog\":{\"density\":0.04,\"height_falloff\":0.3,\"inscatter_radiance\":[0.2,0.25,0.3]},"
        "\"materials\":{\"lamp\":{\"base_color\":0,\"specular\":0,\"emission\":[300,220,120],"
        "\"spot\":{\"beam_angle_deg\":30,\"falloff_angle_deg\":60}}},\"meshes\":{\"q\":{\"primitive\":\"quad\"}},"
        "\"instances\":[{\"mesh\":\"q\",\"material\":\"lamp\",\"transform\":{\"translate\":[1.2,2.5,1.5],"
        "\"rotate_deg\":[-150,0,0],\"scale\":0.2}}]";
    constexpr int kWidth = 64, kHeight = 40;
    hal::RenderConfig config;
    config.width = kWidth;
    config.height = kHeight;
    config.spp = 16;
    config.max_bounces = 3;
    auto cpu = hal::make_backend("cpu"), metal = hal::make_backend("metal");
    for (float t : {0.0f, 20.0f / 24}) {
        io::SceneFile file = compose(scene);
        const auto snapshot = file.scene.program.session.commit(file.scene.evaluate_between(t, t + 0.5f / 24));
        CHECK((snapshot.state->environment == Vec3{0.02f, 0.03f, 0.05f}));
        constexpr std::uint32_t kAll = kFeatureSun | kFeatureFog | kFeatureSpots;
        CHECK((scene::features(*snapshot.state) & kAll) == kAll);
        cpu->upload_snapshot(snapshot);
        metal->upload_snapshot(snapshot);
        const auto a = test::replicate_backend(*metal, config, 16, 100), b = test::replicate_backend(*cpu, config, 16, 900);
        test::compare("composed scene, metal against cpu, t = " + std::to_string(t), kWidth, kHeight, a, b);
        // The plate at the left is green, not red as in the file.
        const auto camera = scene::camera_basis(scene::camera_at(snapshot.state->camera, 0), kWidth, kHeight);
        const float side = t == 0.0f ? 1.0f : -1.0f;
        const Vec3 to = Vec3{-0.8f + 0.1f * side, 0.5f, 0} - camera.position;
        const float depth = dot(to, camera.forward);
        const int x = static_cast<int>((0.5f + 0.5f * dot(to, camera.right) / dot(camera.right, camera.right) / depth) * kWidth);
        const int y = static_cast<int>((0.5f - 0.5f * dot(to, camera.up) / dot(camera.up, camera.up) / depth) * kHeight);
        const auto red = estimate(a, test::region_mean(kWidth, x, x + 1, y - 1, y + 2, 0));
        const auto green = estimate(a, test::region_mean(kWidth, x, x + 1, y - 1, y + 2, 1));
        std::printf("  plate at (%d, %d): red %.4f, green %.4f\n", x, y, red.mean, green.mean);
        CHECK(green.mean > 1.5 * red.mean);
    }
}

}  // namespace

int main() {
    directory = std::filesystem::temp_directory_path() / ("sora_compose_" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    write_model();
    changed_materials_last();
    light_is_what_the_scene_says();
    one_camera_wins();
    mistakes_are_named();
    textures_can_be_taken_away();
    backends_agree();
    std::filesystem::remove_all(directory);
    return test::finish();
}
