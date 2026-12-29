// Images and numbers that help to review a frame: a grey "clay" picture of its shapes, and how much of the finished
// picture is clipped.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "hal/render_backend.hpp"

namespace sora::io {

// 8-bit RGBA, sRGB encoded and without any colour, from RenderOutput::normal, width * height values with row 0 at the
// top. A surface is lit by fixed lights in world space; where nothing was hit (a zero normal) there is a vertical
// gradient. Normals are means over the samples of a pixel, so a length below 1 at an edge blends the two.
std::vector<std::uint8_t> clay_rgba8(std::uint32_t width, std::uint32_t height, std::span<const Vec3> normal);

// Shares, 0 to 100, of the pixels of an 8-bit RGBA image in which R, G and B are all at least kClippedWhite, or all at
// most kCrushedBlack. Both are 0 for an empty image.
struct Exposure {
    double clipped_white_pct = 0.0, crushed_black_pct = 0.0;
};
inline constexpr std::uint8_t kClippedWhite = 250, kCrushedBlack = 5;
Exposure exposure_of(std::span<const std::uint8_t> rgba8);

}  // namespace sora::io
