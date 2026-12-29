// Images without ImageIO: PNG (libpng), JPEG (libjpeg), QOI and Radiance HDR. Linux reads images with this. macOS builds
// it for its tests only, which compare it with ImageIO.
#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "core/scene.hpp"

namespace sora::io::portable {

// As io::load_image() and io::decode_image().
scene::TextureDesc load_image(const std::string& path, bool srgb);
scene::TextureDesc decode_image(std::span<const std::uint8_t> file, bool srgb, const std::string& name);

}  // namespace sora::io::portable
