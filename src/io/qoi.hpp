// QOI (Quite OK Image) lossless codec, written from the public format specification (qoiformat.org).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace sora::io {

// Encodes RGBA8 pixels (row 0 at the top). The file gets 3 channels when every pixel is opaque, else
// 4. Colorspace byte 0 (sRGB with linear alpha). Throws std::invalid_argument on a size mismatch or
// a zero dimension.
std::vector<std::uint8_t> encode_qoi(std::uint32_t width, std::uint32_t height, std::span<const std::uint8_t> rgba8);

struct QoiImage {
    std::uint32_t width = 0, height = 0;
    std::uint8_t channels = 0;
    std::vector<std::uint8_t> rgba8;  // always RGBA, even when the file has 3 channels
};
// Throws std::runtime_error on anything malformed or truncated; never reads out of bounds.
// Images with more than `max_side` pixels along a side are refused before any memory is set aside for them.
QoiImage decode_qoi(const std::vector<std::uint8_t>& bytes, std::uint32_t max_side = UINT32_MAX);
// Creates missing parent directories; throws std::runtime_error("cannot write <path>").
void write_qoi(const std::string& path, std::uint32_t width, std::uint32_t height,
               std::span<const std::uint8_t> rgba8);

}  // namespace sora::io
