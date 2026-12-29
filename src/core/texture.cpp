#include <algorithm>
#include <array>
#include <cmath>

#include "core/scene.hpp"
#include "sora/shared/texture.h"

namespace sora::scene {

std::vector<Texel> texels(const TextureDesc& texture) {
    std::vector<Texel> out(std::size_t{texture.width} * texture.height);
    if (!texture.linear.empty()) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            const float* v = &texture.linear[i * 4];
            out[i] = {{v[0], v[1], v[2]}, v[3]};
        }
        return out;
    }
    std::array<float, 256> decoded;
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        const float v = static_cast<float>(i) / 255.0f;
        decoded[i] = texture.srgb8.empty() ? v : srgb_to_linear(v);
    }
    const std::vector<std::uint8_t>& bytes = texture.srgb8.empty() ? texture.unorm8 : texture.srgb8;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::uint8_t* v = &bytes[i * 4];
        out[i] = {{decoded[v[0]], decoded[v[1]], decoded[v[2]]}, static_cast<float>(v[3]) / 255.0f};
    }
    return out;
}

TextureDesc compact(TextureDesc texture) {
    std::vector<std::uint8_t> bytes(texture.linear.size());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const float v = texture.linear[i];
        if (!(v >= 0.0f && v <= 1.0f)) return texture;
        bytes[i] = static_cast<std::uint8_t>(v * 255.0f + 0.5f);
        if (static_cast<float>(bytes[i]) / 255.0f != v) return texture;
    }
    if (!bytes.empty()) texture = {texture.width, texture.height, {}, {}, std::move(bytes)};
    return texture;
}

TextureDesc normals_from_height(const TextureDesc& height, float scale) {
    const std::vector<Texel> h = texels(height);
    const std::uint32_t width = height.width, rows = height.height;
    TextureDesc map{width, rows, {}, {}};
    map.linear.reserve(h.size() * 4);
    for (std::uint32_t y = 0; y < rows; ++y)
        for (std::uint32_t x = 0; x < width; ++x) {
            const auto at = [&](std::uint32_t i, std::uint32_t j) { return h[std::size_t{j % rows} * width + i % width].color.x; };
            const float right = at(x + 1, y) - at(x + width - 1, y), up = at(x, y + rows - 1) - at(x, y + 1);
            const Vec3 n = normalize(vec3(-0.5f * scale * right, -0.5f * scale * up, 1.0f)) * 0.5f + vec3(0.5f);
            map.linear.insert(map.linear.end(), {n.x, n.y, n.z, 1.0f});
        }
    return map;
}

TextureDesc make_sky(const SkyDesc& sky, std::uint32_t width, std::uint32_t height) {
    TextureDesc map{width, height, {}, {}};
    map.linear.reserve(std::size_t{width} * height * 4);
    const Vec3 sun = normalize(sky.sun_direction);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const Vec3 d = equirect_direction({(static_cast<float>(x) + 0.5f) / static_cast<float>(width),
                                               1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(height)});
            Vec3 c = sky.ground;
            if (d.y > 0.0f) {
                const Vec3 clear = lerp(sky.horizon, sky.zenith, std::sqrt(d.y)) +
                                   sky.sun_glow * std::pow(std::max(dot(d, sun), 0.0f), 64.0f);
                const Vec3 cloudy = sky.zenith * ((1.0f + 2.0f * d.y) / 3.0f);
                c = lerp(clear, cloudy, sky.overcast);
            }
            map.linear.insert(map.linear.end(), {c.x, c.y, c.z, 1.0f});
        }
    }
    return map;
}

TextureDesc make_gradient(const GradientDesc& g) {
    if (!(g.from_deg >= -90.0f && g.from_deg < g.to_deg && g.to_deg <= 90.0f))
        throw std::invalid_argument("a gradient needs elevations with -90 <= from_deg < to_deg <= 90");
    // Nothing changes along the horizon. The rows are close enough for a gradient across a narrow view.
    constexpr std::uint32_t kWidth = 4, kHeight = 1024;
    const float low = std::sin(g.from_deg * kPi / 180.0f), high = std::sin(g.to_deg * kPi / 180.0f);
    TextureDesc map{kWidth, kHeight, {}, {}};
    map.linear.reserve(std::size_t{kWidth} * kHeight * 4);
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        const float height = equirect_direction({0.5f, 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(kHeight)}).y;
        const Vec3 c = lerp(g.bottom, g.top, std::clamp((height - low) / (high - low), 0.0f, 1.0f));
        for (std::uint32_t x = 0; x < kWidth; ++x) map.linear.insert(map.linear.end(), {c.x, c.y, c.z, 1.0f});
    }
    return map;
}

}  // namespace sora::scene
