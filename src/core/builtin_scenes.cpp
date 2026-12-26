#include "core/builtin_scenes.hpp"

#include <array>
#include <cmath>
#include <map>
#include <string>

#include "core/scene_builder.hpp"

namespace sora::scene {

Camera track_camera(const Camera& base, std::uint32_t frame) {
    constexpr float kStep = 0.1f;    // world units per frame
    constexpr float kFollow = 0.6f;  // fraction of the eye's motion that the target follows
    constexpr std::uint32_t kTurn = kTrackFrames - 1;
    const std::uint32_t phase = frame % (2 * kTurn), step = phase <= kTurn ? phase : 2 * kTurn - phase;
    const float offset = (static_cast<float>(step) - 0.5f * static_cast<float>(kTurn)) * kStep;
    const Vec3 right = normalize(cross(base.target - base.position, base.up));
    Camera camera = base;
    camera.position = base.position + right * offset;
    camera.target = base.target + right * (offset * kFollow);
    return camera;
}

Mesh make_quad() {
    return {{{-0.5f, 0, -0.5f}, {-0.5f, 0, 0.5f}, {0.5f, 0, 0.5f}, {0.5f, 0, -0.5f}},
            {},
            {0, 1, 2, 0, 2, 3}};
}

Mesh make_box() {
    Mesh m;
    for (int i = 0; i < 8; ++i)
        m.positions.push_back({(i & 1) ? 0.5f : -0.5f, (i & 2) ? 0.5f : -0.5f, (i & 4) ? 0.5f : -0.5f});
    m.indices = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 4, 6, 0, 6, 2,
                 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3};
    return m;
}

Mesh make_sphere(int subdivisions) {
    const float g = (1.0f + std::sqrt(5.0f)) / 2.0f;
    Mesh m;
    for (Vec3 p : {Vec3{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g},
                   {0, -1, -g}, {0, 1, -g}, {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}})
        m.positions.push_back(normalize(p));
    m.indices = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
                 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> midpoints;
        auto midpoint = [&](std::uint32_t a, std::uint32_t b) {
            auto [it, inserted] = midpoints.try_emplace(std::minmax(a, b), static_cast<std::uint32_t>(m.positions.size()));
            if (inserted) m.positions.push_back(normalize(m.positions[a] + m.positions[b]));
            return it->second;
        };
        std::vector<std::uint32_t> next;
        next.reserve(m.indices.size() * 4);
        for (std::size_t i = 0; i < m.indices.size(); i += 3) {
            const std::uint32_t a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
            const std::uint32_t ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
            next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        m.indices = std::move(next);
    }
    m.normals = m.positions;
    return m;
}

Mesh box_mapped(const Mesh& mesh, Vec3 scale) {
    Mesh out;
    for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
        const std::array<Vec3, 3> p = {mesh.positions[mesh.indices[i]] * scale, mesh.positions[mesh.indices[i + 1]] * scale,
                                       mesh.positions[mesh.indices[i + 2]] * scale};
        const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
        const float x = std::abs(n.x), y = std::abs(n.y), z = std::abs(n.z);
        for (std::size_t k = 0; k < 3; ++k) {
            const Vec3 q = p[k] + scale * 0.5f;
            out.indices.push_back(static_cast<std::uint32_t>(out.positions.size()));
            out.positions.push_back(p[k]);
            if (!mesh.normals.empty()) out.normals.push_back(mesh.normals[mesh.indices[i + k]]);
            if (y >= x && y >= z) out.uvs.push_back({q.x, n.y > 0 ? -q.z : q.z});
            else if (z >= x) out.uvs.push_back({n.z > 0 ? q.x : -q.x, q.y});
            else out.uvs.push_back({n.x > 0 ? -q.z : q.z, q.y});
        }
    }
    return out;
}

namespace {

const Affine kFaceDown = rotation_x(kPi);

// A perfectly white diffuse sphere in a uniform white environment: every pixel must be 1.
Program furnace() {
    Builder b;
    b.instance(b.mesh(make_sphere(5)), b.material(make_material(vec3(1.0f), 1.0f, 0.0f, 0.0f)), identity());
    b.delta.set_environment(vec3(1.0f));
    b.delta.set_camera({{0, 0, 4}, {0, 0, 0}, {0, 1, 0}, 40.0f});
    return b.finish();
}

// Cornell box widened to 16:9, with a metal sphere and a rough, opaque dielectric sphere.
Program cornell() {
    Builder b;
    const auto quad = b.mesh(make_quad());
    const auto sphere = b.mesh(make_sphere(5));
    const auto white = b.material(make_material({0.73f, 0.73f, 0.73f}, 1.0f, 0.0f, 0.0f));
    const auto red = b.material(make_material({0.63f, 0.065f, 0.05f}, 1.0f, 0.0f, 0.0f));
    const auto green = b.material(make_material({0.14f, 0.45f, 0.091f}, 1.0f, 0.0f, 0.0f));
    const auto light = b.material(make_emitter({9.0f, 7.6f, 5.6f}));
    const auto metal = b.material(make_material({0.95f, 0.78f, 0.48f}, 0.32f, 1.0f));
    const auto dielectric = b.material(make_material({0.12f, 0.28f, 0.62f}, 0.4f, 0.0f, 1.0f, 1.5f));

    const float w = 1.8f;  // half width; the box is 2 high and 2 deep
    b.instance(quad, white, scaling({2 * w, 1, 2}));
    b.instance(quad, white, translation({0, 2, 0}) * kFaceDown * scaling({2 * w, 1, 2}));
    b.instance(quad, white, translation({0, 1, -1}) * rotation_x(kPi / 2) * scaling({2 * w, 1, 2}));
    const Affine wall = rotation_x(kPi / 2) * scaling({2, 1, 2});
    b.instance(quad, red, translation({-w, 1, 0}) * rotation_y(kPi / 2) * wall);
    b.instance(quad, green, translation({w, 1, 0}) * rotation_y(-kPi / 2) * wall);
    b.instance(quad, light, translation({0, 1.995f, 0}) * kFaceDown * scaling({1.2f, 1, 0.7f}));
    b.instance(sphere, metal, translation({-0.72f, 0.5f, -0.25f}) * scaling(vec3(0.5f)));
    b.instance(sphere, dielectric, translation({0.68f, 0.42f, 0.25f}) * scaling(vec3(0.42f)));
    b.delta.set_camera({{0, 1, 3.85f}, {0, 1, 0}, {0, 1, 0}, 38.0f});
    return b.finish();
}

// 64 small area lights over a plaza of boxes and spheres.
Program multilight() {
    Builder b;
    const auto quad = b.mesh(make_quad());
    const auto box = b.mesh(make_box());
    const auto sphere = b.mesh(make_sphere(4));
    b.instance(quad, b.material(make_material({0.42f, 0.42f, 0.44f}, 0.35f)), scaling({24, 1, 24}));
    b.instance(quad, b.material(make_material({0.5f, 0.5f, 0.52f}, 1.0f, 0.0f, 0.0f)),
               translation({0, 4, -6.5f}) * rotation_x(kPi / 2) * scaling({24, 1, 8}));

    const std::array<Handle<MaterialDesc>, 5> palette = {
        b.material(make_material({0.80f, 0.33f, 0.22f}, 0.5f)),
        b.material(make_material({0.22f, 0.45f, 0.70f}, 0.4f)),
        b.material(make_material({0.93f, 0.72f, 0.42f}, 0.25f, 1.0f)),
        b.material(make_material({0.75f, 0.75f, 0.72f}, 0.8f)),
        b.material(make_material({0.90f, 0.90f, 0.92f}, 0.2f, 1.0f)),
    };
    for (int z = 0; z < 5; ++z) {
        for (int x = 0; x < 7; ++x) {
            const int k = x * 3 + z * 5;
            const Vec3 at = {(static_cast<float>(x) - 3.0f) * 1.5f, 0.0f, (static_cast<float>(z) - 2.5f) * 1.5f};
            if ((x + z) % 2 == 0) {
                const float r = 0.36f + 0.06f * static_cast<float>(k % 3);
                b.instance(sphere, palette[k % 5], translation(at + vec3(0, r, 0)) * scaling(vec3(r)));
            } else {
                const float h = 0.5f + 0.35f * static_cast<float>(k % 4);
                b.instance(box, palette[k % 5],
                           translation(at + vec3(0, h / 2, 0)) * rotation_y(0.37f * static_cast<float>(k)) *
                               scaling({0.62f, h, 0.62f}));
            }
        }
    }
    for (int z = 0; z < 8; ++z) {
        for (int x = 0; x < 8; ++x) {
            const float hue = static_cast<float>((x * 5 + z * 3) % 8) / 7.0f;  // warm to cool
            const Vec3 color = lerp(vec3(1.0f, 0.62f, 0.30f), vec3(0.38f, 0.62f, 1.0f), hue);
            b.instance(quad, b.material(make_emitter(color * 26.0f)),
                       translation({(static_cast<float>(x) - 3.5f) * 1.5f, 3.2f, (static_cast<float>(z) - 4.2f) * 1.5f}) *
                           kFaceDown * scaling({0.22f, 1, 0.22f}));
        }
    }
    b.delta.set_environment({0.02f, 0.025f, 0.035f});
    b.delta.set_camera({{0, 3.0f, 8.2f}, {0, 0.55f, -0.6f}, {0, 1, 0}, 40.0f});
    return b.finish();
}

// Time-consistency scene. A canopy and a red panel under it move together, so at every single
// instant the panel lies entirely in the canopy's umbra. Red exists only in the panel: with
// direct lighting only, one red photon proves that some ray saw the world at a different time
// than its path did. The canopy also sweeps a motion-blurred shadow over the static floor.
Program moving_shadow() {
    Builder b;
    const auto quad = b.mesh(make_quad());
    const auto box = b.mesh(make_box());
    const auto floor = b.material(make_material({0.0f, 0.65f, 0.65f}, 1.0f, 0.0f, 0.0f));
    const auto panel = b.material(make_material({0.8f, 0.0f, 0.0f}, 1.0f, 0.0f, 0.0f));
    const auto canopy = b.material(make_material({0.0f, 0.5f, 0.7f}, 1.0f, 0.0f, 0.0f));
    b.instance(quad, floor, scaling({12, 1, 8}));
    b.instance(quad, b.material(make_emitter(vec3(320.0f))),
               translation({0, 6, 0}) * kFaceDown * scaling({0.5f, 1, 0.5f}));

    const auto canopy_instance = b.instance(box, canopy, identity());
    const auto panel_instance = b.instance(quad, panel, identity());
    b.delta.set_camera({{0, 3.2f, 7.0f}, {0, 0.45f, 0}, {0, 1, 0}, 34.0f});

    // The pair slides 1.6 units along x while the shutter is open.
    return b.finish([=](float t) {
        const float x0 = -0.8f + 0.8f * std::sin(2.0f * kPi * t);
        const float x1 = x0 + 1.6f;
        const Affine canopy_shape = scaling({1.4f, 0.05f, 1.4f});
        const Affine panel_shape = scaling({0.6f, 1, 0.6f});
        SceneDelta d;
        d.set_transform(canopy_instance, {translation({x0, 1.0f, 0}) * canopy_shape,
                                          translation({x1, 1.0f, 0}) * canopy_shape});
        d.set_transform(panel_instance, {translation({x0, 0.5f, 0}) * panel_shape,
                                         translation({x1, 0.5f, 0}) * panel_shape});
        return d;
    });
}

using Factory = Program (*)();
constexpr std::array<std::pair<std::string_view, Factory>, 5> kScenes = {{
    {"furnace", furnace}, {"cornell", cornell}, {"multilight", multilight}, {"moving_shadow", moving_shadow},
    {"cinema_rain", make_cinema_rain}}};

}  // namespace

std::vector<std::string_view> builtin_scene_names() {
    std::vector<std::string_view> names;
    for (const auto& [name, factory] : kScenes) names.push_back(name);
    return names;
}

Program make_builtin_scene(std::string_view name) {
    for (const auto& [n, factory] : kScenes)
        if (n == name) return factory();
    throw std::invalid_argument("unknown scene: " + std::string(name));
}

}  // namespace sora::scene
