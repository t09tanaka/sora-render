#include "io/exr_writer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace sora::io {

// Numbers in the file are little-endian, as on every machine this builds for.
static_assert(std::endian::native == std::endian::little);

std::uint16_t half_from_float(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16) & 0x8000u, magnitude = bits & 0x7fffffffu;
    std::uint32_t half;
    if (magnitude > 0x7f800000u) {
        half = 0x7e00u;
    } else if (magnitude >= 0x38800000u) {  // normal from 2^-14 on
        half = std::min((magnitude - 0x38000000u + 0x0fffu + ((magnitude >> 13) & 1u)) >> 13, 0x7bffu);
    } else {  // a multiple of 2^-24
        half = static_cast<std::uint32_t>(std::nearbyint(std::fabs(value) * 0x1p24f));
    }
    return static_cast<std::uint16_t>(sign | half);
}

namespace {

struct Channel {
    const char* name;
    const Vec3* pixels;
    float Vec3::* component;
};

template <class T>
void put(std::string& out, T value) {
    char bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    out.append(bytes, sizeof(T));
}

void put_name(std::string& out, const char* name) { out.append(name, std::strlen(name) + 1); }

void attribute(std::string& out, const char* name, const char* type, const std::string& value) {
    put_name(out, name);
    put_name(out, type);
    put(out, static_cast<std::int32_t>(value.size()));
    out += value;
}

template <class... T>
std::string packed(T... values) {
    std::string out;
    (put(out, values), ...);
    return out;
}

}  // namespace

void write_exr(const std::string& path, std::uint32_t width, std::uint32_t height, std::span<const Vec3> rgb,
               std::span<const Vec3> albedo, std::span<const Vec3> normal) {
    const std::size_t pixels = std::size_t{width} * height;
    if (width == 0 || height == 0 || rgb.size() != pixels || (!albedo.empty() && albedo.size() != pixels) ||
        (!normal.empty() && normal.size() != pixels))
        throw std::invalid_argument(path + ": the image does not have the size of the file");

    // The format wants channels in the order of the bytes of their names, in the header and in every line.
    std::vector<Channel> channels = {{"B", rgb.data(), &Vec3::z}, {"G", rgb.data(), &Vec3::y}, {"R", rgb.data(), &Vec3::x}};
    if (!albedo.empty())
        channels.insert(channels.end(), {{"albedo.B", albedo.data(), &Vec3::z},
                                         {"albedo.G", albedo.data(), &Vec3::y},
                                         {"albedo.R", albedo.data(), &Vec3::x}});
    if (!normal.empty())
        channels.insert(channels.end(), {{"normal.X", normal.data(), &Vec3::x},
                                         {"normal.Y", normal.data(), &Vec3::y},
                                         {"normal.Z", normal.data(), &Vec3::z}});

    std::string header;
    put(header, std::int32_t{20000630});  // magic number
    put(header, std::int32_t{2});         // version 2, scanlines, one part
    std::string list;
    for (const Channel& c : channels) {
        put_name(list, c.name);
        put(list, std::int32_t{1});  // half
        put(list, std::int32_t{0});  // pLinear and three reserved bytes
        put(list, std::int32_t{1});  // x sampling
        put(list, std::int32_t{1});  // y sampling
    }
    list.push_back('\0');
    const std::string window = packed(std::int32_t{0}, std::int32_t{0}, static_cast<std::int32_t>(width - 1),
                                      static_cast<std::int32_t>(height - 1));
    attribute(header, "channels", "chlist", list);
    attribute(header, "compression", "compression", std::string(1, '\0'));
    attribute(header, "dataWindow", "box2i", window);
    attribute(header, "displayWindow", "box2i", window);
    attribute(header, "lineOrder", "lineOrder", std::string(1, '\0'));  // top to bottom
    attribute(header, "pixelAspectRatio", "float", packed(1.0f));
    attribute(header, "screenWindowCenter", "v2f", packed(0.0f, 0.0f));
    attribute(header, "screenWindowWidth", "float", packed(1.0f));
    header.push_back('\0');

    const std::uint64_t line_bytes = std::uint64_t{width} * channels.size() * sizeof(std::uint16_t);
    if (line_bytes > INT32_MAX) throw std::invalid_argument(path + ": the image is too wide for an EXR file");
    const std::uint64_t first_line = header.size() + std::uint64_t{height} * sizeof(std::uint64_t);
    for (std::uint32_t y = 0; y < height; ++y) put(header, first_line + y * (8 + line_bytes));

    const std::filesystem::path file(path);
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
    std::ofstream out(file, std::ios::binary);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<std::uint16_t> line(std::size_t{width} * channels.size());
    for (std::uint32_t y = 0; y < height; ++y) {
        std::uint16_t* value = line.data();
        for (const Channel& c : channels)
            for (std::uint32_t x = 0; x < width; ++x)
                *value++ = half_from_float(c.pixels[std::size_t{y} * width + x].*c.component);
        const std::string start = packed(static_cast<std::int32_t>(y), static_cast<std::int32_t>(line_bytes));
        out.write(start.data(), static_cast<std::streamsize>(start.size()));
        out.write(reinterpret_cast<const char*>(line.data()), static_cast<std::streamsize>(line_bytes));
    }
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path);
}

}  // namespace sora::io
