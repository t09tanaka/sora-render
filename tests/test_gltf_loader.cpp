// The procedural arm of glb_arm.hpp through the loader, the skinning and both backends.
// `test_gltf_loader <file.glb>` only writes that model, for runs of sora-cli by hand.
#include <cmath>
#include <filesystem>

#include <unistd.h>

#include "glb_arm.hpp"
#include "io/gltf_loader.hpp"
#include "test_util.hpp"

using namespace sora;
namespace arm = test::arm;

namespace {

bool near(float a, float b) { return std::abs(a - b) < 1e-5f; }
bool near(Vec3 a, Vec3 b) { return near(a.x, b.x) && near(a.y, b.y) && near(a.z, b.z); }

// Where linear blend skinning must put the rest point p, with the elbow turned by `angle` about z.
Vec3 bend(Vec3 p, Vec3 origin, float angle, float weight) {
    const float c = std::cos(angle), s = std::sin(angle);
    const Vec3 rel = p - origin;
    const Vec3 turned = vec3(c * rel.x - s * rel.y, s * rel.x + c * rel.y, rel.z) + origin;
    return lerp(p, turned, weight);
}

void check_pose(const scene::Mesh& mesh, const scene::Mesh& rest, float angle) {
    CHECK(mesh.positions.size() == static_cast<std::size_t>(arm::kVertices) && mesh.normals.size() == mesh.positions.size());
    float worst_position = 0, worst_normal = 0;
    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
        const float w = arm::elbow_weight(rest.positions[i].y);
        const Vec3 position = bend(rest.positions[i], vec3(0, arm::kElbow, 0), angle, w);
        // The blended matrix is a shear-free 2 x 2 block in the plane of the turn and 1 along z. Its cofactor
        // matrix takes (nx, ny, nz) to (a nx - b ny, b nx + a ny, (a^2 + b^2) nz).
        const float a = 1 - w + w * std::cos(angle), b = w * std::sin(angle);
        const Vec3 n = rest.normals[i];
        const Vec3 normal = normalize(vec3(a * n.x - b * n.y, b * n.x + a * n.y, (a * a + b * b) * n.z));
        worst_position = std::max(worst_position, length(mesh.positions[i] - position));
        worst_normal = std::max(worst_normal, length(mesh.normals[i] - normal));
    }
    std::printf("  angle %.4f: worst position error %.2g, worst normal error %.2g\n", angle, worst_position,
                worst_normal);
    CHECK(worst_position < 1e-5f && worst_normal < 1e-5f);
}

double difference(const hal::RenderOutput& a, const hal::RenderOutput& b) {
    double d = 0;
    for (std::size_t i = 0; i < a.linear.size(); ++i) d += length(a.linear[i] - b.linear[i]);
    return d / static_cast<double>(a.linear.size());
}

void backend_frames(const std::string& path, const char* name) {
    auto gltf = io::load_gltf(path);
    auto& session = gltf.program.session;
    auto backend = hal::make_backend(name);
    hal::RenderConfig config;
    config.width = 64;
    config.height = 36;
    config.spp = 4;
    hal::RenderOutput before, after;
    const auto initial = backend->upload_snapshot(session.current());
    backend->render(config, before);
    CHECK(initial.blas_builds == 3 && initial.vertex_reupload_bytes == 0);
    const auto snapshot = session.commit(gltf.program.evaluate(arm::kBendSeconds));
    CHECK(snapshot.dirty == scene::DirtyBits::Points);
    const auto resent = backend->upload_snapshot(snapshot);
    backend->render(config, after);
    std::printf("%-5s bend: reupload %llu bytes, %u BLAS, image difference %.4f, mean %.4f\n", name,
                static_cast<unsigned long long>(resent.vertex_reupload_bytes), resent.blas_builds,
                difference(before, after), after.stats.mean_luminance);
    // Positions and normals of the arm only; lamp and wall stay as they are.
    CHECK(resent.vertex_reupload_bytes == 2u * arm::kVertices * sizeof(Vec3));
    CHECK(resent.index_bytes == 0 && resent.blas_builds == 1);
    CHECK(difference(before, after) > 1e-3 && before.stats.mean_luminance > 0.01);
    for (const auto* out : {&before, &after})
        CHECK(out->stats.nan_count == 0 && out->stats.inf_count == 0 && out->stats.time_mismatch_count == 0);
}

// A triangle and a camera that both slide along x within one second, without any skin. The mirrored copy of
// the triangle does not move.
void moving_nodes(const std::filesystem::path& directory) {
    arm::Glb g;
    const int points = g.add(std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0}, 5126, "VEC3", 3);
    const int times = g.add(std::vector<float>{0, 1}, 5126, "SCALAR", 1);
    const int slide = g.add(std::vector<float>{0, 0, 0, 2, 0, 0}, 5126, "VEC3", 3);
    const std::string s = std::to_string(slide), t = std::to_string(times);
    const std::string path = (directory / "moving.glb").string();
    arm::write(path, g.finish(
        "\"nodes\":[{\"children\":[1,2]},{\"mesh\":0},{\"camera\":0},{\"mesh\":0,\"scale\":[-1,1,1]}],"
        "\"cameras\":[{\"type\":\"perspective\",\"perspective\":{\"yfov\":1,\"znear\":0.1}}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":" + std::to_string(points) + "}}]}],"
        "\"animations\":[{\"samplers\":[{\"input\":" + t + ",\"output\":" + s + "}],"
        "\"channels\":[{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"translation\"}}]}]"));
    auto gltf = io::load_gltf(path);
    CHECK(gltf.data->skinned.empty() && gltf.data->moving.size() == 1 && gltf.data->camera_animated);
    auto& session = gltf.program.session;
    const auto& state = [&]() -> const scene::SceneState& { return *session.current().state; };
    // The mirrored instance has its own mesh with the winding turned, so that its front still faces +z.
    CHECK(state().meshes.size() == 2);
    CHECK(state().meshes[1].value->data->indices == (std::vector<std::uint32_t>{0, 2, 1}));
    const auto snapshot = session.commit(gltf.program.evaluate(0.5f));
    CHECK(snapshot.dirty == scene::DirtyBits::Transform);
    CHECK(near(state().instances[0].value->transform.open.t, vec3(1, 0, 0)));
    CHECK(near(state().instances[1].value->transform.open.t, vec3(0, 0, 0)));
    CHECK(near(state().camera.position, vec3(1, 0, 0)) && near(gltf.camera_at(1.0f).position, vec3(2, 0, 0)));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        arm::write(argv[1], arm::glb());
        return 0;
    }
    const auto directory = std::filesystem::temp_directory_path() / ("sora_gltf_" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    const std::string path = (directory / "arm.glb").string();
    const std::vector<std::uint8_t> model = arm::glb();
    arm::write(path, model);

    auto gltf = io::load_gltf(path);
    for (const auto& warning : gltf.data->warnings) std::printf("  warning: %s\n", warning.c_str());
    CHECK(gltf.data->warnings.empty());
    CHECK(gltf.data->skinned.size() == 1 && gltf.data->skinned[0].animated && gltf.data->moving.empty());
    CHECK(gltf.data->skeleton.joints.size() == 6 && gltf.data->skeleton.channels.size() == 1);
    CHECK(gltf.data->camera_node && !gltf.data->camera_animated);
    CHECK(near(gltf.data->camera.position, vec3(0, 1, 4)) && near(gltf.data->camera.target, vec3(0, 1, 3)));

    auto& session = gltf.program.session;
    const auto handle = gltf.data->skinned[0].handle;
    const auto mesh = [&] { return *session.current().state->meshes[handle.index].value->data; };
    const scene::Mesh rest = mesh();
    check_pose(rest, rest, 0);
    CHECK(near(rest.positions[arm::kVertices - arm::kSides], vec3(arm::kRadius, 2, 0)));
    session.commit(gltf.program.evaluate(0.25f));
    check_pose(mesh(), rest, kPi / 4);
    session.commit(gltf.program.evaluate(arm::kBendSeconds));
    check_pose(mesh(), rest, kPi / 2);
    // The tip of the arm, straight above the elbow before, now lies beside it.
    CHECK(near(mesh().positions[arm::kVertices - arm::kSides], vec3(-1, arm::kElbow + arm::kRadius, 0)));

    const auto& state = *session.current().state;
    CHECK(state.materials.size() == 3 && state.materials[1].value->emission == vec3(8.0f));

    moving_nodes(directory);
    backend_frames(path, "cpu");
    backend_frames(path, "metal");

    // Broken files are refused instead of read past their end.
    const std::string broken = (directory / "broken.glb").string();
    for (std::size_t size : {std::size_t{3}, std::size_t{40}, model.size() - 64}) {
        arm::write(broken, {model.begin(), model.begin() + static_cast<std::ptrdiff_t>(size)});
        CHECK(test::throws([&] { io::load_gltf(broken); }));
    }
    CHECK(test::throws([&] { io::load_gltf((directory / "no_such_file.glb").string()); }));

    // The text form: buffers as data URI, and as a file next to it, but not outside of the directory.
    const auto text = [&](const std::string& uri, const char* count) {
        const std::string json =
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":36,\"uri\":\"" + uri +
            "\"}],\"bufferViews\":[{\"buffer\":0,\"byteLength\":36}],\"accessors\":[{\"bufferView\":0,"
            "\"componentType\":5126,\"count\":" + count + ",\"type\":\"VEC3\"}],\"meshes\":[{\"primitives\":"
            "[{\"attributes\":{\"POSITION\":0}}]}],\"nodes\":[{\"mesh\":0,\"scale\":[2,2,2]}]}";
        const std::string file = (directory / "triangle.gltf").string();
        io::write_text(file, json);
        return io::load_gltf(file);
    };
    // The floats (0, 0, 0), (1, 0, 0), (0, 1, 0).
    const std::string data = "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA";
    auto triangle = text(data, "3");
    CHECK(triangle.program.session.current().state->meshes[0].value->data->positions[1] == vec3(1, 0, 0));
    CHECK(triangle.data->warnings.size() == 2);  // no light, no camera
    CHECK(near(triangle.data->camera.target, vec3(1, 1, 0)));  // framed around the scaled triangle
    CHECK(test::throws([&] { text(data, "4"); }));             // one vertex past the buffer
    arm::write((directory / "tri.bin").string(),
               {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0});
    CHECK(!test::throws([&] { text("tri.bin", "3"); }));
    CHECK(test::throws([&] { text("../tri.bin", "3"); }));

    std::filesystem::remove_all(directory);
    return test::finish();
}
