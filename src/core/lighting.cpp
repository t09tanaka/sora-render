// What the path tracing mode knows about light besides the list of lamps: tables to aim at the environment map, how
// often to aim at what, and the shapes of spots.
#include <algorithm>
#include <array>
#include <cmath>

#include "core/scene.hpp"
#include "sora/shared/texture.h"

namespace sora::scene {

namespace {

// Half the diagonal of the box around everything that is drawn, in the middle of the shutter interval.
float scene_radius(const SceneState& state) {
    Vec3 low = vec3(INFINITY), high = vec3(-INFINITY);
    for (const auto& slot : state.instances) {
        if (!slot.value || !is_drawn(*slot.value)) continue;
        const Affine m = lerp(slot.value->transform.open, slot.value->transform.close, 0.5f);
        for (Vec3 p : state.meshes[slot.value->mesh.index].value->data->positions) {
            const Vec3 q = transform_point(m, p);
            low = {std::min(low.x, q.x), std::min(low.y, q.y), std::min(low.z, q.z)};
            high = {std::max(high.x, q.x), std::max(high.y, q.y), std::max(high.z, q.z)};
        }
    }
    return 0.5f * length(high - low);
}

}  // namespace

SkyTable build_sky_table(const TextureDesc& map) {
    const std::size_t width = map.width, height = map.height, count = width * height;
    std::array<float, 256> decoded;
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        const float v = static_cast<float>(i) / 255.0f;
        decoded[i] = map.srgb8.empty() ? v : srgb_to_linear(v);
    }
    const std::vector<std::uint8_t>& bytes = map.srgb8.empty() ? map.unorm8 : map.srgb8;
    // Maps may have 16384 x 16384 texels. Only three rows are held apart from the map and the table: the luminance of
    // each texel, and the largest one of it and its two neighbours.
    struct Row {
        std::vector<float> value, peak;
    };
    std::array<Row, 3> ring;
    const auto load = [&](std::size_t y) {
        Row& row = ring[y % 3];
        row.value.resize(width);
        row.peak.resize(width);
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t i = (y * width + x) * 4;
            const Vec3 c = map.linear.empty() ? vec3(decoded[bytes[i]], decoded[bytes[i + 1]], decoded[bytes[i + 2]])
                                              : vec3(map.linear[i], map.linear[i + 1], map.linear[i + 2]);
            row.value[x] = std::max(luminance(c), 0.0f);
        }
        for (std::size_t x = 0; x < width; ++x)
            row.peak[x] = std::max({row.value[(x + width - 1) % width], row.value[x], row.value[(x + 1) % width]});
    };

    SkyTable table;
    table.entries.resize(height + count);
    std::vector<double> rows(height, 0.0), columns(width);
    const auto sine = [&](std::size_t y) {
        return std::sin(static_cast<double>(kPi) * (static_cast<double>(y) + 0.5) / static_cast<double>(height));
    };
    double total = 0.0;
    load(0);
    for (std::size_t y = 0; y < height; ++y) {
        if (y + 1 < height) load(y + 1);
        const Row &above = ring[(y > 0 ? y - 1 : 0) % 3], &here = ring[y % 3], &below = ring[std::min(y + 1, height - 1) % 3];
        const double weight = sine(y);
        for (std::size_t x = 0; x < width; ++x) {
            const float peak = std::max({above.peak[x], here.peak[x], below.peak[x]});
            columns[x] = static_cast<double>(peak) * weight;
            rows[y] += columns[x];
            table.integral += static_cast<double>(here.value[x]) * weight;
            table.entries[height + y * width + x].density = peak;  // the density follows once the total is known
        }
        total += rows[y];
        const std::vector<AliasEntry> alias = build_alias_table(columns);
        for (std::size_t x = 0; x < width; ++x) {
            table.entries[height + y * width + x].threshold = alias[x].threshold;
            table.entries[height + y * width + x].alias = alias[x].alias;
        }
    }
    const double texel_count = static_cast<double>(count);
    table.integral *= 2.0 * static_cast<double>(kPi) * static_cast<double>(kPi) / texel_count;
    for (std::size_t y = 0; y < height; ++y) {
        const double weight = sine(y);
        for (std::size_t x = 0; x < width; ++x) {
            float& density = table.entries[height + y * width + x].density;
            density = total > 0.0 ? static_cast<float>(static_cast<double>(density) * weight / total * texel_count) : 0.0f;
        }
    }
    const std::vector<AliasEntry> alias = build_alias_table(rows);
    for (std::size_t y = 0; y < height; ++y) table.entries[y] = {alias[y].threshold, alias[y].alias, 0.0f};
    return table;
}

SkyLights build_sky_lights(const SceneState& state, const DrawList& list, const SkyTable& table) {
    SkyLights s{};
    if (state.environment_map) {
        s.map_width = state.environment_map->width;
        s.map_height = state.environment_map->height;
    }
    const float edge = std::sin(state.sun.angular_diameter_deg * kPi / 720.0f);  // of a quarter of the diameter
    s.sun_chord2 = 4.0f * edge * edge;
    s.sun_direction = normalize(state.sun.direction);
    if (state.sun.enabled) s.sun_radiance = state.sun.radiance;

    // Light that each of them may bring to a surface: the lamps from about as far away as the scene is large.
    double light[3] = {0.0, state.environment_map ? table.integral : 0.0,
                       static_cast<double>(luminance(s.sun_radiance) * kPi * s.sun_chord2)};
    if (light[1] > 0.0 || light[2] > 0.0) {
        const double radius = std::max(static_cast<double>(scene_radius(state)), 1e-6);
        light[0] = list.light_power / (radius * radius);
    } else if (!list.lights.empty()) {
        light[0] = 1.0;
    }
    // This is a guess, so half of the samples are dealt out evenly.
    const double total = light[0] + light[1] + light[2];
    const auto count = static_cast<double>((light[0] > 0.0) + (light[1] > 0.0) + (light[2] > 0.0));
    const auto share = [&](double v) { return v > 0.0 ? static_cast<float>(0.5 / count + 0.5 * v / total) : 0.0f; };
    s.lamp_share = share(light[0]);
    s.map_share = share(light[1]);
    s.sun_share = share(light[2]);
    return s;
}

std::vector<EmissionProfile> build_emission_profiles(const SceneState& state) {
    std::vector<EmissionProfile> profiles(state.materials.size());
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        const auto it = state.spots.find(static_cast<std::uint32_t>(i));
        const SpotDesc spot = it == state.spots.end() ? SpotDesc{} : it->second;
        EmissionProfile& p = profiles[i];
        p.beam_cos = std::cos(spot.beam_angle_deg * kPi / 360.0f);
        p.falloff_cos = std::cos(spot.falloff_angle_deg * kPi / 360.0f);
        p.curve_count = static_cast<std::uint32_t>(spot.curve.size());
        std::copy(spot.curve.begin(), spot.curve.end(), p.curve);
        p.hidden = state.hidden_from_camera.contains(static_cast<std::uint32_t>(i)) ? 1u : 0u;
        p.gobo_period = spot.gobo_period;
        p.gobo_open = spot.gobo_open;
        p.gobo_softness = spot.gobo_softness;
        p.gobo_cos = std::cos(spot.gobo_angle_deg * kPi / 180.0f);
        p.gobo_sin = std::sin(spot.gobo_angle_deg * kPi / 180.0f);
    }
    return profiles;
}

}  // namespace sora::scene
