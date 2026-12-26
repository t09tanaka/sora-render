// Film look of the 8-bit display image: a colour lookup table and emulsion grain. The linear output,
// and with it every measurement, never sees either.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "sora/shared/vec.h"

namespace sora::hal {

struct Lut3d {
    std::uint32_t size = 0;  // entries per axis, 2..256
    Vec3 domain_min{0, 0, 0}, domain_max{1, 1, 1};
    std::vector<Vec3> table;  // size^3 entries, red varies fastest
};

struct Look {
    std::shared_ptr<const Lut3d> lut;  // null for none; applied to display-encoded colours
    float grain = 0.0f;                // relative noise of the light in the midtones, 0 for none, at most 1
};

// Throws std::invalid_argument for a malformed table.
void validate(const Lut3d& lut);
// Trilinear interpolation; colours outside the domain are clamped to it. The table must be valid.
Vec3 apply_lut(const Lut3d& lut, Vec3 color);
// LUT, then grain, for pixel (x, y) of a picture that is `height` pixels high.
Vec3 apply_look(const Look& look, Vec3 display, std::uint32_t seed, std::uint32_t x, std::uint32_t y,
                std::uint32_t height);

}  // namespace sora::hal
