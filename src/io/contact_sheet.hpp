// Several images of one size in a grid, each with its name in a corner.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace sora::io {

struct Sheet {
    std::uint32_t width = 0, height = 0;
    std::vector<std::uint8_t> rgba8;
};
// An empty sheet of `columns` x `rows` cells.
Sheet make_sheet(std::uint32_t cell_width, std::uint32_t cell_height, std::uint32_t columns, std::uint32_t rows);
// Puts an image of the cell size into cell (column, row), with `label` over its top left corner. Labels have capital
// letters, digits and spaces; of those only the ones of the six views are drawn.
void place(Sheet& sheet, std::uint32_t cell_width, std::uint32_t cell_height, std::uint32_t column, std::uint32_t row,
           std::span<const std::uint8_t> rgba8, const std::string& label);

}  // namespace sora::io
