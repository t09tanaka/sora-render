// Writes PNG files that io::write_png() cannot: any bit depth, colour type and gamma. Without compression.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace test {

// `rows` holds the samples as they are in the file, most significant byte first, without filter bytes. `gamma` is that of
// the gAMA chunk, 1 for linear data; 0 leaves the chunk out. Colour types: 0 gray, 2 RGB, 4 gray and alpha, 6 RGBA.
inline std::vector<std::uint8_t> png_file(std::uint32_t width, std::uint32_t height, int depth, int color_type, double gamma,
                                          const std::vector<std::uint8_t>& rows) {
    using Bytes = std::vector<std::uint8_t>;
    const auto big = [](Bytes& out, std::uint32_t v) {
        for (int k = 24; k >= 0; k -= 8) out.push_back(static_cast<std::uint8_t>(v >> k));
    };
    Bytes file = {137, 80, 78, 71, 13, 10, 26, 10};
    const auto chunk = [&](const std::string& name, const Bytes& data) {
        big(file, static_cast<std::uint32_t>(data.size()));
        Bytes body(name.begin(), name.end());
        body.insert(body.end(), data.begin(), data.end());
        std::uint32_t crc = 0xffffffffu;
        for (std::uint8_t b : body) {
            crc ^= b;
            for (int k = 0; k < 8; ++k) crc = crc >> 1 ^ (crc & 1u ? 0xedb88320u : 0u);
        }
        file.insert(file.end(), body.begin(), body.end());
        big(file, ~crc);
    };
    Bytes header;
    big(header, width);
    big(header, height);
    header.insert(header.end(), {static_cast<std::uint8_t>(depth), static_cast<std::uint8_t>(color_type), 0, 0, 0});
    chunk("IHDR", header);
    if (gamma > 0) {
        Bytes g;
        big(g, static_cast<std::uint32_t>(gamma * 100000 + 0.5));
        chunk("gAMA", g);
    }
    Bytes raw;
    const std::size_t stride = rows.size() / height;
    for (std::size_t y = 0; y < height; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rows.begin() + static_cast<std::ptrdiff_t>(y * stride),
                   rows.begin() + static_cast<std::ptrdiff_t>((y + 1) * stride));
    }
    // One stored block, which holds up to 65535 bytes.
    const auto size = static_cast<std::uint32_t>(raw.size());
    Bytes z = {0x78, 0x01, 1, static_cast<std::uint8_t>(size), static_cast<std::uint8_t>(size >> 8),
               static_cast<std::uint8_t>(~size), static_cast<std::uint8_t>(~size >> 8)};
    std::uint32_t a = 1, b = 0;
    for (std::uint8_t v : raw) {
        z.push_back(v);
        a = (a + v) % 65521;
        b = (b + a) % 65521;
    }
    big(z, b << 16 | a);
    chunk("IDAT", z);
    chunk("IEND", {});
    return file;
}

// 16-bit samples as they are in a PNG file.
inline std::vector<std::uint8_t> big_endian(const std::vector<std::uint16_t>& samples) {
    std::vector<std::uint8_t> out;
    for (std::uint16_t v : samples) out.insert(out.end(), {static_cast<std::uint8_t>(v >> 8), static_cast<std::uint8_t>(v)});
    return out;
}

}  // namespace test
