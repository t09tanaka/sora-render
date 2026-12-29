#include "io/image_qa.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "sora/shared/film.h"

namespace sora::io {

namespace {

// Display values of the background at the top and the bottom. The darkest surface is lighter than both.
constexpr float kTop = 0.22f, kBottom = 0.42f;

// Linear grey of a surface with the unit normal n: a key light from the upper right front, a weak fill from the other
// side, and an ambient light that is a little stronger from above.
float shade(Vec3 n) {
    static const Vec3 key = normalize(vec3(0.45f, 0.75f, 0.48f)), fill = normalize(vec3(-0.7f, 0.2f, 0.4f));
    const float ambient = 0.17f + 0.04f * (0.5f + 0.5f * n.y);
    return ambient + 0.48f * std::max(dot(n, key), 0.0f) + 0.10f * std::max(dot(n, fill), 0.0f);
}

}  // namespace

std::vector<std::uint8_t> clay_rgba8(std::uint32_t width, std::uint32_t height, std::span<const Vec3> normal) {
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (normal.size() != pixels) throw std::invalid_argument("a clay image needs the normal image");
    std::vector<std::uint8_t> rgba(pixels * 4, 255);
    for (std::uint32_t y = 0; y < height; ++y) {
        const float down = height > 1 ? static_cast<float>(y) / static_cast<float>(height - 1) : 0.0f;
        const float background = kTop + (kBottom - kTop) * down;
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * width + x;
            const Vec3 n = normal[i];
            const float length = std::sqrt(dot(n, n));
            float value = background;
            if (length > 1e-4f)
                value += std::min(length, 1.0f) * (srgb_encode(shade(n * (1.0f / length))) - background);
            const auto grey = static_cast<std::uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
            rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = grey;
        }
    }
    return rgba;
}

Exposure exposure_of(std::span<const std::uint8_t> rgba8) {
    const std::size_t pixels = rgba8.size() / 4;
    if (pixels == 0) return {};
    std::size_t white = 0, black = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        const std::uint8_t r = rgba8[i * 4], g = rgba8[i * 4 + 1], b = rgba8[i * 4 + 2];
        white += std::min({r, g, b}) >= kClippedWhite;
        black += std::max({r, g, b}) <= kCrushedBlack;
    }
    const double percent = 100.0 / static_cast<double>(pixels);
    return {static_cast<double>(white) * percent, static_cast<double>(black) * percent};
}

}  // namespace sora::io
