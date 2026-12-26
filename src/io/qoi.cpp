#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "io/qoi.hpp"

namespace sora::io {

namespace {

constexpr std::uint8_t kMagic[4] = {'q', 'o', 'i', 'f'};
constexpr std::size_t kHeaderSize = 14;
constexpr std::size_t kEndSize = 8;
constexpr std::uint64_t kMaxPixels = 400000000;
constexpr std::uint8_t kEndMarker[kEndSize] = {0, 0, 0, 0, 0, 0, 0, 1};

// Tags. RGB and RGBA are checked first because their bytes also match the 2-bit tags.
constexpr std::uint8_t kOpIndex = 0x00;
constexpr std::uint8_t kOpDiff = 0x40;
constexpr std::uint8_t kOpLuma = 0x80;
constexpr std::uint8_t kOpRun = 0xc0;
constexpr std::uint8_t kOpRgb = 0xfe;
constexpr std::uint8_t kOpRgba = 0xff;

struct Pixel {
    std::uint8_t r, g, b, a;
};
static_assert(sizeof(Pixel) == 4, "Pixel must be packed so it compares as one 32-bit word");

// Equality and hashing on the packed word. The hash is the one from the specification.
std::uint32_t word(const Pixel& p) {
    std::uint32_t w;
    std::memcpy(&w, &p, sizeof w);
    return w;
}
std::uint32_t hash(const Pixel& p) {
    return (p.r * 3u + p.g * 5u + p.b * 7u + p.a * 11u) % 64u;
}

void put_be32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v >> 24);
    p[1] = static_cast<std::uint8_t>(v >> 16);
    p[2] = static_cast<std::uint8_t>(v >> 8);
    p[3] = static_cast<std::uint8_t>(v);
}

std::uint32_t get_be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}

}  // namespace

std::vector<std::uint8_t> encode_qoi(std::uint32_t width, std::uint32_t height,
                                     std::span<const std::uint8_t> rgba8) {
    if (width == 0 || height == 0) throw std::invalid_argument("qoi: zero dimension");
    const std::uint64_t count = std::uint64_t(width) * height;
    if (rgba8.size() != count * 4) throw std::invalid_argument("qoi: pixel buffer does not match width * height * 4");

    bool opaque = true;
    for (std::size_t i = 3; i < rgba8.size(); i += 4) {
        if (rgba8[i] != 255) {
            opaque = false;
            break;
        }
    }
    const std::uint8_t channels = opaque ? 3 : 4;

    // Worst case is one RGBA op (5 bytes) per pixel; the vector is shrunk to the real size at the end.
    std::vector<std::uint8_t> out(kHeaderSize + count * 5 + kEndSize);
    std::uint8_t* p = out.data();
    std::memcpy(p, kMagic, 4);
    put_be32(p + 4, width);
    put_be32(p + 8, height);
    p[12] = channels;
    p[13] = 0;
    p += kHeaderSize;

    Pixel prev{0, 0, 0, 255};
    Pixel table[64] = {};  // zero-initialised, as the format requires
    std::uint32_t run = 0;
    const std::uint8_t* src = rgba8.data();
    for (std::uint64_t i = 0; i < count; ++i, src += 4) {
        const Pixel px{src[0], src[1], src[2], src[3]};
        if (word(px) == word(prev)) {
            ++run;
            if (run == 62 || i + 1 == count) {
                *p++ = static_cast<std::uint8_t>(kOpRun | (run - 1));
                run = 0;
            }
            continue;
        }
        if (run > 0) {
            *p++ = static_cast<std::uint8_t>(kOpRun | (run - 1));
            run = 0;
        }

        const std::uint32_t h = hash(px);
        if (word(table[h]) == word(px)) {
            *p++ = static_cast<std::uint8_t>(kOpIndex | h);
        } else {
            table[h] = px;
            if (px.a == prev.a) {
                // Deltas wrap modulo 256, as the decoder adds them back modulo 256.
                const int dr = static_cast<std::int8_t>(px.r - prev.r);
                const int dg = static_cast<std::int8_t>(px.g - prev.g);
                const int db = static_cast<std::int8_t>(px.b - prev.b);
                if (dr >= -2 && dr <= 1 && dg >= -2 && dg <= 1 && db >= -2 && db <= 1) {
                    *p++ = static_cast<std::uint8_t>(kOpDiff | ((dr + 2) << 4) | ((dg + 2) << 2) | (db + 2));
                } else {
                    const int dr_dg = dr - dg;
                    const int db_dg = db - dg;
                    if (dg >= -32 && dg <= 31 && dr_dg >= -8 && dr_dg <= 7 && db_dg >= -8 && db_dg <= 7) {
                        *p++ = static_cast<std::uint8_t>(kOpLuma | (dg + 32));
                        *p++ = static_cast<std::uint8_t>(((dr_dg + 8) << 4) | (db_dg + 8));
                    } else {
                        *p++ = kOpRgb;
                        *p++ = px.r;
                        *p++ = px.g;
                        *p++ = px.b;
                    }
                }
            } else {
                *p++ = kOpRgba;
                *p++ = px.r;
                *p++ = px.g;
                *p++ = px.b;
                *p++ = px.a;
            }
        }
        prev = px;
    }
    std::memcpy(p, kEndMarker, kEndSize);
    p += kEndSize;
    out.resize(static_cast<std::size_t>(p - out.data()));
    return out;
}

QoiImage decode_qoi(const std::vector<std::uint8_t>& bytes, std::uint32_t max_side) {
    if (bytes.size() < kHeaderSize + kEndSize) throw std::runtime_error("qoi: file too short");
    const std::uint8_t* data = bytes.data();
    if (std::memcmp(data, kMagic, 4) != 0) throw std::runtime_error("qoi: bad magic");

    QoiImage image;
    image.width = get_be32(data + 4);
    image.height = get_be32(data + 8);
    image.channels = data[12];
    if (image.width == 0 || image.height == 0) throw std::runtime_error("qoi: zero dimension");
    if (image.width > max_side || image.height > max_side)
        throw std::runtime_error("qoi: images may have at most " + std::to_string(max_side) + " pixels along a side");
    const std::uint64_t count = std::uint64_t(image.width) * image.height;
    if (count > kMaxPixels) throw std::runtime_error("qoi: image has too many pixels");
    if (image.channels != 3 && image.channels != 4) throw std::runtime_error("qoi: channels must be 3 or 4");
    if (std::memcmp(data + bytes.size() - kEndSize, kEndMarker, kEndSize) != 0)
        throw std::runtime_error("qoi: missing end marker");

    // Ops are read from [pos, end). Every read is checked against end before it happens.
    const std::size_t end = bytes.size() - kEndSize;
    image.rgba8.resize(static_cast<std::size_t>(count * 4));
    std::uint8_t* out = image.rgba8.data();
    Pixel table[64] = {};
    Pixel px{0, 0, 0, 255};
    std::size_t pos = kHeaderSize;
    std::uint64_t done = 0;

    while (done < count) {
        if (pos >= end) throw std::runtime_error("qoi: data ends before all pixels are decoded");
        const std::uint8_t tag = data[pos++];
        // Pixels this op produces. Only a run repeats the previous pixel without touching the table.
        std::uint64_t copies = 1;
        bool updates_table = true;
        if (tag == kOpRgb || tag == kOpRgba) {
            const std::size_t n = tag == kOpRgb ? 3 : 4;
            if (end - pos < n) throw std::runtime_error("qoi: data ends inside a pixel");
            px.r = data[pos];
            px.g = data[pos + 1];
            px.b = data[pos + 2];
            if (n == 4) px.a = data[pos + 3];
            pos += n;
        } else {
            switch (tag & 0xc0) {
                case kOpIndex:
                    px = table[tag & 0x3f];
                    break;
                case kOpDiff: {
                    const int dr = ((tag >> 4) & 3) - 2;
                    const int dg = ((tag >> 2) & 3) - 2;
                    const int db = (tag & 3) - 2;
                    px.r = static_cast<std::uint8_t>(px.r + dr);
                    px.g = static_cast<std::uint8_t>(px.g + dg);
                    px.b = static_cast<std::uint8_t>(px.b + db);
                    break;
                }
                case kOpLuma: {
                    if (end - pos < 1) throw std::runtime_error("qoi: data ends inside a LUMA op");
                    const std::uint8_t second = data[pos++];
                    const int dg = (tag & 0x3f) - 32;
                    const int dr = dg + (second >> 4) - 8;
                    const int db = dg + (second & 0x0f) - 8;
                    px.r = static_cast<std::uint8_t>(px.r + dr);
                    px.g = static_cast<std::uint8_t>(px.g + dg);
                    px.b = static_cast<std::uint8_t>(px.b + db);
                    break;
                }
                default:  // kOpRun
                    copies = (tag & 0x3f) + 1u;
                    updates_table = false;
                    break;
            }
        }
        if (copies > count - done) throw std::runtime_error("qoi: data decodes past the last pixel");
        for (std::uint64_t k = 0; k < copies; ++k, out += 4) {
            out[0] = px.r;
            out[1] = px.g;
            out[2] = px.b;
            out[3] = px.a;
        }
        done += copies;
        if (updates_table) table[hash(px)] = px;
    }
    if (pos != end) throw std::runtime_error("qoi: unexpected data after the last pixel");
    return image;
}

void write_qoi(const std::string& path, std::uint32_t width, std::uint32_t height,
               std::span<const std::uint8_t> rgba8) {
    const std::vector<std::uint8_t> bytes = encode_qoi(width, height, rgba8);
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path);
}

}  // namespace sora::io
