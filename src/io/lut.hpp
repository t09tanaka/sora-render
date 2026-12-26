// Adobe .cube files with a 3D lookup table.
#pragma once

#include <string>

#include "hal/look.hpp"

namespace sora::io {

// Throws std::runtime_error naming the line number.
hal::Lut3d parse_cube(const std::string& text);
// Throws std::runtime_error("cannot read <path>") when the file cannot be opened.
hal::Lut3d load_cube(const std::string& path);

}  // namespace sora::io
