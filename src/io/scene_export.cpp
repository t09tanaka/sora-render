// Interchange outputs for comparing against other renderers: scene JSON and raw linear HDR.
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "io/io.hpp"

namespace sora::io {

static_assert(std::endian::native == std::endian::little, "the HDR dump is little-endian");
static_assert(sizeof(Vec3) == 3 * sizeof(float), "the HDR dump assumes packed float3");

void write_hdr(const std::string& path, std::span<const Vec3> linear) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(linear.data()),
               static_cast<std::streamsize>(linear.size() * sizeof(Vec3)));
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path);
}

namespace {

// %.9g round-trips any finite float; JSON has no NaN or infinity.
void number(std::string& out, float value) {
    if (!std::isfinite(value)) throw std::runtime_error("scene export: non-finite value");
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.9g", static_cast<double>(value));
    out += buffer;
}

void triple(std::string& out, Vec3 v) {
    out += '[';
    number(out, v.x);
    out += ',';
    number(out, v.y);
    out += ',';
    number(out, v.z);
    out += ']';
}

template <class Range, class Write>
void array(std::string& out, const Range& items, Write write) {
    out += '[';
    bool first = true;
    for (const auto& item : items) {
        if (!first) out += ',';
        first = false;
        write(item);
    }
    out += ']';
}

// A camera without a usable basis would reach the other renderer as NaN. The negated comparison
// also rejects non-finite cameras.
void require_usable(const scene::Camera& c) {
    const Vec3 forward = c.target - c.position;
    const float scale = length(forward) * length(c.up);
    if (!(scale > 0.0f) || !(length(cross(forward, c.up)) > 1e-6f * scale))
        throw std::runtime_error("scene export: degenerate camera (position equals target, or up is parallel "
                                 "to the view)");
    if (!(c.vfov_deg > 0.0f && c.vfov_deg < 180.0f))
        throw std::runtime_error("scene export: vfov_deg must be between 0 and 180");
}

}  // namespace

std::string scene_json(const std::string& scene, const scene::SceneState& state, const hal::RenderConfig& config,
                       const std::vector<scene::Camera>& cameras) {
    if (scene::features(state) != 0)
        throw std::runtime_error("scene export does not support textures, holes, glass, environment maps and fog");
    std::string out = "{\"schema\":1,\"scene\":\"" + scene + "\"";  // built-in names need no escaping
    out += ",\"width\":" + std::to_string(config.width) + ",\"height\":" + std::to_string(config.height);
    out += ",\"max_bounces\":" + std::to_string(config.max_bounces);
    out += ",\"exposure_ev\":";
    number(out, config.exposure_ev);
    out += ",\"environment\":";
    triple(out, state.environment);

    // Mesh and material indices are slot indices; free slots are null.
    out += ",\n\"materials\":";
    array(out, state.materials, [&](const auto& slot) {
        if (!slot.value) {
            out += "null";
            return;
        }
        const Material& m = *slot.value;
        out += "{\"base_color\":";
        triple(out, m.base_color);
        out += ",\"roughness\":";
        number(out, m.roughness);
        out += ",\"metallic\":";
        number(out, m.metallic);
        out += ",\"specular\":";
        number(out, m.specular);
        out += ",\"ior\":";
        number(out, m.ior);
        out += ",\"emission\":";
        triple(out, m.emission);
        out += '}';
    });

    out += ",\n\"meshes\":";
    array(out, state.meshes, [&](const auto& slot) {
        if (!slot.value) {
            out += "null";
            return;
        }
        const scene::Mesh& mesh = *slot.value->data;
        out += "{\"positions\":";
        array(out, mesh.positions, [&](Vec3 v) { triple(out, v); });
        out += ",\"normals\":";
        array(out, mesh.normals, [&](Vec3 v) { triple(out, v); });
        out += ",\"indices\":";
        array(out, mesh.indices, [&](std::uint32_t i) { out += std::to_string(i); });
        out += '}';
    });

    out += ",\n\"instances\":";
    array(out, scene::build_draw_list(state).instances, [&](const scene::DrawInstance& in) {
        if (!(in.transform.open == in.transform.close))
            throw std::runtime_error("scene export does not support moving instances");
        const Affine& m = in.transform.open;
        out += "{\"mesh\":" + std::to_string(in.mesh) + ",\"material\":" + std::to_string(in.material);
        out += ",\"columns\":[";
        triple(out, m.c0);
        out += ',';
        triple(out, m.c1);
        out += ',';
        triple(out, m.c2);
        out += ',';
        triple(out, m.t);
        out += "]}";
    });

    out += ",\n\"cameras\":";
    array(out, cameras, [&](const scene::Camera& c) {
        require_usable(c);
        out += "{\"position\":";
        triple(out, c.position);
        out += ",\"target\":";
        triple(out, c.target);
        out += ",\"up\":";
        triple(out, c.up);
        out += ",\"vfov_deg\":";
        number(out, c.vfov_deg);
        out += '}';
    });
    out += "}\n";
    return out;
}

}  // namespace sora::io
