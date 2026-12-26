#include "hal/look.hpp"

#include <stdexcept>

#include "hal/cpu_ref/parallel.hpp"
#include "sora/shared/film.h"
#include "sora/shared/optics.h"

namespace sora::hal {

namespace {

struct View {
    const Vec3* pixels;
    std::uint32_t w, h;
    std::uint32_t width() const { return w; }
    std::uint32_t height() const { return h; }
    Vec3 at(int x, int y) const {
        const int cx = x < 0 ? 0 : x >= static_cast<int>(w) ? static_cast<int>(w) - 1 : x;
        const int cy = y < 0 ? 0 : y >= static_cast<int>(h) ? static_cast<int>(h) - 1 : y;
        return pixels[static_cast<std::size_t>(cy) * w + static_cast<std::size_t>(cx)];
    }
};

}  // namespace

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

std::vector<Vec3> apply_optics(const Look& look, std::span<const Vec3> linear, std::uint32_t width,
                               std::uint32_t height, CameraBasis camera) {
    const bool glow = look.bloom > 0.0f || look.halation > 0.0f;
    const OpticsParams p{look.bloom,
                         look.bloom_threshold,
                         look.halation,
                         look.vignette,
                         look.chromatic_aberration,
                         length(camera.right),
                         length(camera.up),
                         glow ? glow_levels(height) : 0u,
                         width,
                         height,
                         0u,
                         0u};
    const View picture{linear.data(), width, height};

    std::vector<Vec3> levels[kMaxGlowLevels];
    const auto view = [&](std::uint32_t k) {
        return View{levels[k].data(), glow_side(width, k), glow_side(height, k)};
    };
    const auto each_pixel = [](std::uint32_t w, std::uint32_t h, auto&& body) {
        parallel_for(w * h, [&](std::uint32_t i) { body(i, i % w, i / w); });
    };
    for (std::uint32_t k = 0; k < p.levels; ++k) {
        const std::uint32_t w = glow_side(width, k), h = glow_side(height, k);
        levels[k].resize(std::size_t{w} * h);
        if (k == 0)
            each_pixel(w, h, [&](std::uint32_t i, std::uint32_t x, std::uint32_t y) {
                levels[0][i] = glow_extract(picture, x, y, p.threshold);
            });
        else
            each_pixel(w, h, [&](std::uint32_t i, std::uint32_t x, std::uint32_t y) {
                levels[k][i] = glow_down(view(k - 1), x, y);
            });
    }
    for (std::uint32_t k = p.levels > 0 ? p.levels - 1 : 0; k-- > 0;)
        each_pixel(glow_side(width, k), glow_side(height, k), [&](std::uint32_t i, std::uint32_t x, std::uint32_t y) {
            levels[k][i] = glow_up(view(k + 1), levels[k][i], x, y);
        });

    const View bloom = glow ? view(0) : picture;
    const View halo = glow && p.levels > 1 ? view(1) : bloom;
    std::vector<Vec3> seen(linear.size());
    each_pixel(width, height, [&](std::uint32_t i, std::uint32_t x, std::uint32_t y) {
        seen[i] = optics_pixel(p, picture, bloom, halo, x, y);
    });
    return seen;
}

}  // namespace sora::hal
