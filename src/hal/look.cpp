#include "hal/look.hpp"

#include <stdexcept>

#include "sora/shared/film.h"

namespace sora::hal {

void validate(const Lut3d& lut) {
    const std::size_t n = lut.size;
    if (n < 2 || n > 256 || lut.table.size() != n * n * n)
        throw std::invalid_argument("LUT: the table must have 2..256 entries per axis");
    if (!(lut.domain_max.x > lut.domain_min.x && lut.domain_max.y > lut.domain_min.y &&
          lut.domain_max.z > lut.domain_min.z))
        throw std::invalid_argument("LUT: the domain is empty");
}

Vec3 apply_lut(const Lut3d& lut, Vec3 color) {
    const std::size_t n = lut.size;
    const LutAxis x = lut_axis(color.x, lut.domain_min.x, lut.domain_max.x, lut.size);
    const LutAxis y = lut_axis(color.y, lut.domain_min.y, lut.domain_max.y, lut.size);
    const LutAxis z = lut_axis(color.z, lut.domain_min.z, lut.domain_max.z, lut.size);
    const Vec3* c = lut.table.data() + (z.index * n + y.index) * n + x.index;
    return lut_trilinear(c[0], c[1], c[n], c[n + 1], c[n * n], c[n * n + 1], c[n * n + n], c[n * n + n + 1], x.fraction,
                         y.fraction, z.fraction);
}

Vec3 apply_look(const Look& look, Vec3 display, std::uint32_t seed, std::uint32_t x, std::uint32_t y,
                std::uint32_t height) {
    if (look.lut) display = apply_lut(*look.lut, display);
    if (look.grain > 0.0f) display = film_grain(display, look.grain, seed, x, y, height);
    return display;
}

}  // namespace sora::hal
