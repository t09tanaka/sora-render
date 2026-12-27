// A small OpenEXR 2.0 writer of its own: scanlines of 16-bit half floats without compression.
#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "sora/shared/vec.h"

namespace sora::io {

// The nearest IEEE 754 binary16 number, ties to even. What is too large, infinity included, becomes the
// largest finite one, 65504; NaN stays NaN.
std::uint16_t half_from_float(float value);

// `rgb` as the channels R, G and B, row 0 at the top. `albedo` and `normal` add the layers albedo.R/G/B and
// normal.X/Y/Z; empty leaves them out. Creates missing parent directories. Throws std::runtime_error if the
// file cannot be written, std::invalid_argument if the sizes do not fit.
void write_exr(const std::string& path, std::uint32_t width, std::uint32_t height, std::span<const Vec3> rgb,
               std::span<const Vec3> albedo = {}, std::span<const Vec3> normal = {});

}  // namespace sora::io
