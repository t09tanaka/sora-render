// The clay picture has no colour and shows shapes, and the shares of clipped pixels are exact at their limits.
#include <array>
#include <cstdint>
#include <vector>

#include "io/image_qa.hpp"
#include "test_util.hpp"

using namespace sora;

namespace {

void clay_is_grey_and_shaded() {
    // Background, up, down, towards the key light, half covered, background.
    const std::vector<Vec3> normal{vec3(0.0f), vec3(0.0f, 1.0f, 0.0f), vec3(0.0f, -1.0f, 0.0f),
                                   normalize(vec3(0.45f, 0.75f, 0.48f)), vec3(0.0f, 0.5f, 0.0f), vec3(0.0f)};
    const auto rgba = io::clay_rgba8(1, 6, normal);
    CHECK(rgba.size() == 24);
    std::array<int, 6> grey{};
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK(rgba[i * 4] == rgba[i * 4 + 1] && rgba[i * 4] == rgba[i * 4 + 2]);
        CHECK(rgba[i * 4 + 3] == 255);
        grey[i] = rgba[i * 4];
    }
    CHECK(grey[0] == 56 && grey[5] == 107);  // 0.22 at the top, 0.42 at the bottom
    CHECK(grey[2] > grey[5]);                // even the underside stands out from the background
    CHECK(grey[3] > grey[1] && grey[1] > grey[2]);
    const float behind = 0.22f + 0.2f * 0.8f;  // of row 4
    CHECK(grey[4] > static_cast<int>(behind * 255.0f) && grey[4] < grey[1]);
    CHECK(test::throws([&] { io::clay_rgba8(2, 6, normal); }));
}

std::vector<std::uint8_t> flat(std::size_t pixels, std::uint8_t value) {
    std::vector<std::uint8_t> rgba(pixels * 4, value);
    for (std::size_t i = 0; i < pixels; ++i) rgba[i * 4 + 3] = 255;
    return rgba;
}

void exposure_counts_at_the_limits() {
    const auto is = [](const std::vector<std::uint8_t>& rgba, double white, double black) {
        const io::Exposure e = io::exposure_of(rgba);
        return e.clipped_white_pct == white && e.crushed_black_pct == black;
    };
    CHECK(is({}, 0.0, 0.0));
    CHECK(is(flat(7, 255), 100.0, 0.0));
    CHECK(is(flat(7, 250), 100.0, 0.0));
    CHECK(is(flat(7, 249), 0.0, 0.0));
    CHECK(is(flat(7, 128), 0.0, 0.0));
    CHECK(is(flat(7, 6), 0.0, 0.0));
    CHECK(is(flat(7, 5), 0.0, 100.0));
    CHECK(is(flat(7, 0), 0.0, 100.0));
    // One channel inside the range is enough to count as neither.
    CHECK(is({255, 255, 249, 255, 0, 6, 0, 255}, 0.0, 0.0));
    // 1 white and 3 black of 8.
    std::vector<std::uint8_t> mixed = flat(8, 100);
    for (std::size_t c = 0; c < 3; ++c) {
        mixed[c] = 252;
        for (std::size_t i = 1; i < 4; ++i) mixed[i * 4 + c] = 3;
    }
    CHECK(is(mixed, 12.5, 37.5));
}

}  // namespace

int main() {
    clay_is_grey_and_shaded();
    exposure_counts_at_the_limits();
    return test::finish();
}
