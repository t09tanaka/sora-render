#include "io/contact_sheet.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>

namespace sora::io {

namespace {

// 5 x 7 pixels, one row per byte, the leftmost pixel in bit 4.
const std::map<char, std::array<std::uint8_t, 7>> kGlyphs = {
    {'4', {2, 6, 10, 18, 31, 2, 2}},        {'5', {31, 16, 30, 1, 1, 17, 14}},
    {'A', {14, 17, 17, 31, 17, 17, 17}},    {'B', {30, 17, 17, 30, 17, 17, 30}},
    {'C', {14, 17, 16, 16, 16, 17, 14}},    {'E', {31, 16, 16, 30, 16, 16, 31}},
    {'F', {31, 16, 16, 30, 16, 16, 16}},    {'I', {14, 4, 4, 4, 4, 4, 14}},
    {'K', {17, 18, 20, 24, 20, 18, 17}},    {'L', {16, 16, 16, 16, 16, 16, 31}},
    {'M', {17, 27, 21, 21, 17, 17, 17}},    {'N', {17, 17, 25, 21, 19, 17, 17}},
    {'O', {14, 17, 17, 17, 17, 17, 14}},    {'P', {30, 17, 17, 30, 16, 16, 16}},
    {'R', {30, 17, 17, 30, 20, 18, 17}},    {'S', {15, 16, 16, 14, 1, 1, 30}},
    {'T', {31, 4, 4, 4, 4, 4, 4}},
};
constexpr std::uint8_t kGap = 64;  // grey of the lines between cells

}  // namespace

Sheet make_sheet(std::uint32_t cell_width, std::uint32_t cell_height, std::uint32_t columns, std::uint32_t rows) {
    Sheet sheet{cell_width * columns, cell_height * rows, {}};
    sheet.rgba8.assign(std::size_t{sheet.width} * sheet.height * 4, 255);
    return sheet;
}

void place(Sheet& sheet, std::uint32_t cell_width, std::uint32_t cell_height, std::uint32_t column, std::uint32_t row,
           std::span<const std::uint8_t> rgba8, const std::string& label) {
    const std::uint32_t x0 = column * cell_width, y0 = row * cell_height;
    if (rgba8.size() != std::size_t{cell_width} * cell_height * 4 || x0 + cell_width > sheet.width ||
        y0 + cell_height > sheet.height)
        throw std::invalid_argument("contact sheet: the image does not fit its cell");
    const auto pixel = [&](std::uint32_t x, std::uint32_t y) { return &sheet.rgba8[(std::size_t{y} * sheet.width + x) * 4]; };
    for (std::uint32_t y = 0; y < cell_height; ++y)
        std::copy_n(&rgba8[std::size_t{y} * cell_width * 4], std::size_t{cell_width} * 4, pixel(x0, y0 + y));
    const auto fill = [&](std::uint32_t left, std::uint32_t top, std::uint32_t w, std::uint32_t h, std::uint8_t grey) {
        for (std::uint32_t y = top; y < std::min(top + h, y0 + cell_height); ++y)
            for (std::uint32_t x = left; x < std::min(left + w, x0 + cell_width); ++x) std::fill_n(pixel(x, y), 3, grey);
    };
    if (column > 0) fill(x0, y0, 1, cell_height, kGap);
    if (row > 0) fill(x0, y0, cell_width, 1, kGap);

    const std::uint32_t scale = std::max(1u, cell_height / 160u);
    fill(x0 + 2 * scale, y0 + 2 * scale, (static_cast<std::uint32_t>(label.size()) * 6 + 3) * scale, 11 * scale, 0);
    for (std::size_t i = 0; i < label.size(); ++i) {
        const auto glyph = kGlyphs.find(label[i]);
        if (glyph == kGlyphs.end()) continue;
        for (std::uint32_t y = 0; y < 7; ++y)
            for (std::uint32_t x = 0; x < 5; ++x)
                if (glyph->second[y] >> (4 - x) & 1)
                    fill(x0 + (4 + 6 * static_cast<std::uint32_t>(i) + x) * scale, y0 + (4 + y) * scale, scale, scale, 255);
    }
}

}  // namespace sora::io
