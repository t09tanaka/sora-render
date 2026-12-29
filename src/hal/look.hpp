// Look of the 8-bit display image: what the lens and the film add to the light, a colour lookup table and
// emulsion grain. The linear output, and with it every measurement, never sees any of it.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "sora/shared/sampling.h"
#include "sora/shared/vec.h"

namespace sora::hal {

struct Lut3d {
    std::uint32_t size = 0;  // entries per axis, 2..256
    Vec3 domain_min{0, 0, 0}, domain_max{1, 1, 1};
    std::vector<Vec3> table;  // size^3 entries, red varies fastest
};

struct Look {
    std::uint32_t film = 0;  // kFilm* of sora/shared/tonemap.h: 0 for AgX, also plain sRGB
    std::shared_ptr<const Lut3d> lut;  // null for none; applied to display-encoded colours
    float grain = 0.0f;                // relative noise of the light in the midtones, 0 for none, at most 1
    // Optics, on scene-linear light before the display transform; all strengths from 0 (none) to 1.
    float bloom = 0.0f;                 // glow around what is brighter than the threshold
    float bloom_threshold = 1.0f;       // luminance from which bloom and halation take their light
    float halation = 0.0f;              // wide red glow of light scattered back through the emulsion
    float vignette = 0.0f;              // natural cos^4 falloff towards the corners
    float chromatic_aberration = 0.0f;  // lateral: red and blue images of slightly different sizes
};

inline bool has_optics(const Look& look) {
    return look.bloom > 0.0f || look.halation > 0.0f || look.vignette > 0.0f || look.chromatic_aberration > 0.0f;
}

// Throws std::invalid_argument for a malformed table.
void validate(const Lut3d& lut);
// Trilinear interpolation; colours outside the domain are clamped to it. The table must be valid.
Vec3 apply_lut(const Lut3d& lut, Vec3 color);
// LUT, then grain, for pixel (x, y) of a picture that is `height` pixels high.
Vec3 apply_look(const Look& look, Vec3 display, std::uint32_t seed, std::uint32_t x, std::uint32_t y,
                std::uint32_t height);
// The image as the lens and the film see it: scene-linear, the same size as `linear`.
std::vector<Vec3> apply_optics(const Look& look, std::span<const Vec3> linear, std::uint32_t width,
                               std::uint32_t height, CameraBasis camera);

}  // namespace sora::hal
