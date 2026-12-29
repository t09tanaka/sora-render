#include "io/portable_image.hpp"

#include <png.h>

#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdio>  // before jpeglib.h, which needs FILE and size_t
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <jpeglib.h>

#include "io/qoi.hpp"
#include "sora/shared/texture.h"

namespace sora::io::portable {

namespace {

using Bytes = std::vector<std::uint8_t>;

std::runtime_error unreadable(const std::string& name, const std::string& why = "") {
    return std::runtime_error("cannot read image " + name + (why.empty() ? "" : ": " + why));
}

// Before any memory is set aside for the pixels.
void check_size(std::uint64_t width, std::uint64_t height, const std::string& name) {
    if (width > scene::kMaxTextureSide || height > scene::kMaxTextureSide)
        throw std::runtime_error(name + ": images may have at most " + std::to_string(scene::kMaxTextureSide) +
                                 " pixels along a side");
    if (width == 0 || height == 0) throw unreadable(name);
}

scene::TextureDesc from_bytes(std::uint32_t width, std::uint32_t height, Bytes rgba8, bool srgb) {
    scene::TextureDesc t{width, height, {}, {}};
    (srgb ? t.srgb8 : t.unorm8) = std::move(rgba8);
    return t;
}

// ---- PNG --------------------------------------------------------------------------------------
// libpng reports errors by longjmp(). So everything that owns memory lives outside the function that calls setjmp().

struct Png {
    std::span<const std::uint8_t> file;
    std::size_t read = 0;
    png_structp png = nullptr;
    png_infop info = nullptr;
    std::uint32_t width = 0, height = 0;
    int depth = 0;
    bool linear = false;  // says its gAMA chunk
    Bytes pixels;         // RGBA, 8 or 16 bits, most significant byte first
    std::vector<png_bytep> rows;
    ~Png() { png_destroy_read_struct(&png, &info, nullptr); }
};

void png_from_memory(png_structp png, png_bytep out, png_size_t count) {
    Png& p = *static_cast<Png*>(png_get_io_ptr(png));
    if (count > p.file.size() - p.read) png_error(png, "the file ends early");
    std::memcpy(out, p.file.data() + p.read, count);
    p.read += count;
}

void png_quiet(png_structp, png_const_charp) {}
[[noreturn]] void png_give_up(png_structp png, png_const_charp) { png_longjmp(png, 1); }

// False if libpng gave up.
bool read_png_header(Png& p) {
    if (setjmp(png_jmpbuf(p.png))) return false;
    png_set_read_fn(p.png, &p, png_from_memory);
    png_set_user_limits(p.png, 0x7fffffffu, 0x7fffffffu);  // check_size() says it better
    png_read_info(p.png, p.info);
    p.width = png_get_image_width(p.png, p.info);
    p.height = png_get_image_height(p.png, p.info);
    return true;
}

bool read_png_pixels(Png& p) {
    if (setjmp(png_jmpbuf(p.png))) return false;
    png_fixed_point gamma = 0;
    p.linear = png_get_gAMA_fixed(p.png, p.info, &gamma) != 0 && gamma == PNG_FP_1;
    // Palettes, gray and few bits become RGBA; the numbers stay as they are, whatever gamma the file claims.
    png_set_expand(p.png);
    png_set_gray_to_rgb(p.png);
    png_set_add_alpha(p.png, 0xffff, PNG_FILLER_AFTER);
    png_set_interlace_handling(p.png);
    png_read_update_info(p.png, p.info);
    p.depth = png_get_bit_depth(p.png, p.info);
    const std::size_t stride = png_get_rowbytes(p.png, p.info);
    p.pixels.resize(stride * p.height);
    p.rows.resize(p.height);
    for (std::size_t y = 0; y < p.height; ++y) p.rows[y] = p.pixels.data() + y * stride;
    png_read_image(p.png, p.rows.data());
    return true;
}

scene::TextureDesc decode_png(std::span<const std::uint8_t> file, bool srgb, const std::string& name) {
    Png p;
    p.file = file;
    p.png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, png_give_up, png_quiet);
    if (p.png) p.info = png_create_info_struct(p.png);
    if (!p.info || !read_png_header(p)) throw unreadable(name);
    check_size(p.width, p.height, name);
    if (!read_png_pixels(p)) throw unreadable(name);
    if (p.depth == 8) return from_bytes(p.width, p.height, std::move(p.pixels), srgb);
    std::vector<float> values(std::size_t{p.width} * p.height * 4);
    for (std::size_t i = 0; i < values.size(); ++i) {
        float v = static_cast<float>(p.pixels[i * 2] << 8 | p.pixels[i * 2 + 1]) / 65535.0f;
        if (srgb && !p.linear && i % 4 != 3) v = srgb_to_linear(v);
        values[i] = v;
    }
    return {p.width, p.height, std::move(values), {}};
}

// ---- JPEG -------------------------------------------------------------------------------------

struct Jpeg {
    jpeg_decompress_struct info{};
    jpeg_error_mgr errors{};
    std::jmp_buf failed;
    Bytes pixels;
    ~Jpeg() { jpeg_destroy_decompress(&info); }  // does nothing to one that was never created
};

[[noreturn]] void jpeg_give_up(j_common_ptr info) { std::longjmp(static_cast<Jpeg*>(info->client_data)->failed, 1); }
void jpeg_quiet(j_common_ptr) {}

bool read_jpeg_header(Jpeg& j, std::span<const std::uint8_t> file) {
    if (setjmp(j.failed)) return false;
    jpeg_create_decompress(&j.info);
    jpeg_mem_src(&j.info, const_cast<unsigned char*>(file.data()), static_cast<unsigned long>(file.size()));
    return jpeg_read_header(&j.info, TRUE) == JPEG_HEADER_OK;
}

bool read_jpeg_pixels(Jpeg& j) {
    if (setjmp(j.failed)) return false;
    j.info.out_color_space = JCS_RGB;  // from gray and YCbCr; CMYK is refused
    jpeg_start_decompress(&j.info);
    const std::size_t width = j.info.output_width;
    j.pixels.assign(width * j.info.output_height * 4, 255);
    while (j.info.output_scanline < j.info.output_height) {
        std::uint8_t* row = j.pixels.data() + std::size_t{j.info.output_scanline} * width * 4;
        JSAMPROW into = row;
        jpeg_read_scanlines(&j.info, &into, 1);
        // RGB to RGBA in place, from the end.
        for (std::size_t x = width; x-- > 0;) {
            std::memmove(row + x * 4, row + x * 3, 3);
            row[x * 4 + 3] = 255;
        }
    }
    jpeg_finish_decompress(&j.info);
    return true;
}

scene::TextureDesc decode_jpeg(std::span<const std::uint8_t> file, bool srgb, const std::string& name) {
    Jpeg j;
    j.info.err = jpeg_std_error(&j.errors);
    j.errors.error_exit = jpeg_give_up;
    j.errors.output_message = jpeg_quiet;
    j.info.client_data = &j;
    if (!read_jpeg_header(j, file)) throw unreadable(name);
    check_size(j.info.image_width, j.info.image_height, name);
    if (!read_jpeg_pixels(j)) throw unreadable(name);
    return from_bytes(j.info.output_width, j.info.output_height, std::move(j.pixels), srgb);
}

// ---- Radiance HDR -----------------------------------------------------------------------------
// Pixels of three 8-bit mantissas and one exponent, run-length encoded in one of two ways or not at all.

class Hdr {
public:
    Hdr(std::span<const std::uint8_t> file, const std::string& name) : file_(file), name_(name) {}

    scene::TextureDesc read() {
        bool rgbe = false;
        for (std::string_view line = text_line(); !line.empty(); line = text_line()) {
            if (line.starts_with("FORMAT=")) {
                if (line != "FORMAT=32-bit_rle_rgbe") throw unreadable(name_, "only RGBE pixels are supported");
                rgbe = true;
            }
        }
        const std::string resolution(text_line());
        char ys = 0, xs = 0;
        unsigned long width = 0, height = 0;
        if (std::sscanf(resolution.c_str(), "%cY %lu %cX %lu", &ys, &height, &xs, &width) != 4 ||
            (ys != '-' && ys != '+') || (xs != '-' && xs != '+') || !rgbe)
            throw unreadable(name_);
        check_size(width, height, name_);
        std::vector<float> values(std::size_t{width} * height * 4, 1.0f);
        Bytes row(std::size_t{width} * 4);
        for (std::size_t y = 0; y < height; ++y) {
            read_row(row);
            const std::size_t to_y = ys == '-' ? y : height - 1 - y;
            for (std::size_t x = 0; x < width; ++x) {
                const std::uint8_t* p = &row[x * 4];
                const float unit = p[3] ? std::ldexp(1.0f, p[3] - 136) : 0.0f;
                float* out = &values[(to_y * width + (xs == '+' ? x : width - 1 - x)) * 4];
                for (int k = 0; k < 3; ++k) out[k] = static_cast<float>(p[k]) * unit;
            }
        }
        return {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), std::move(values), {}};
    }

private:
    std::uint8_t byte() {
        if (at_ == file_.size()) throw unreadable(name_, "the file ends early");
        return file_[at_++];
    }
    std::string_view text_line() {
        const std::size_t start = at_;
        while (byte() != '\n') {}
        return {reinterpret_cast<const char*>(file_.data()) + start, at_ - start - 1};
    }

    void read_row(Bytes& row) {
        const std::size_t width = row.size() / 4;
        std::uint8_t p[4] = {byte(), byte(), byte(), byte()};
        if (width >= 8 && width < 32768 && p[0] == 2 && p[1] == 2 && std::size_t{p[2]} << 8 == (width & ~std::size_t{255}) &&
            p[3] == (width & 255)) {
            for (std::size_t channel = 0; channel < 4; ++channel)  // one after the other
                for (std::size_t x = 0; x < width;) {
                    std::size_t count = byte();
                    const bool run = count > 128;
                    if (run) count -= 128;
                    if (count == 0 || count > width - x) throw unreadable(name_, "malformed run of pixels");
                    const std::uint8_t repeated = run ? byte() : 0;
                    for (; count > 0; --count, ++x) row[x * 4 + channel] = run ? repeated : byte();
                }
            return;
        }
        // Flat pixels, among which (1, 1, 1, n) repeats the one before n times. Those in a row count in base 256.
        int shift = 0;
        for (std::size_t x = 0; x < width;) {
            if (p[0] == 1 && p[1] == 1 && p[2] == 1) {
                const std::size_t count = std::size_t{p[3]} << shift;
                if (x == 0 || shift > 16 || count > width - x) throw unreadable(name_, "malformed run of pixels");
                for (std::size_t i = 0; i < count; ++i, ++x) std::memcpy(&row[x * 4], &row[(x - 1) * 4], 4);
                shift += 8;
            } else {
                std::memcpy(&row[x++ * 4], p, 4);
                shift = 0;
            }
            if (x < width)
                for (std::uint8_t& b : p) b = byte();
        }
    }

    std::span<const std::uint8_t> file_;
    const std::string& name_;
    std::size_t at_ = 0;
};

bool begins(std::span<const std::uint8_t> file, std::string_view with) {
    return file.size() >= with.size() && std::memcmp(file.data(), with.data(), with.size()) == 0;
}

// By what is in the file, not by its name.
scene::TextureDesc decode(std::span<const std::uint8_t> file, bool srgb, const std::string& name) {
    if (begins(file, "\x89PNG\r\n\x1a\n")) return decode_png(file, srgb, name);
    if (begins(file, "\xff\xd8\xff")) return decode_jpeg(file, srgb, name);
    if (begins(file, "#?")) return Hdr(file, name).read();
    throw unreadable(name, "without ImageIO only PNG, JPEG, QOI and Radiance HDR are read");
}

}  // namespace

scene::TextureDesc load_image(const std::string& path, bool srgb) {
    std::ifstream file(path, std::ios::binary);
    std::error_code ignored;
    if (!file || std::filesystem::is_directory(path, ignored)) throw std::runtime_error("cannot read " + path);
    const Bytes bytes(std::istreambuf_iterator<char>(file), {});
    if (std::filesystem::path(path).extension() == ".qoi") {
        QoiImage image = decode_qoi(bytes, scene::kMaxTextureSide);
        return from_bytes(image.width, image.height, std::move(image.rgba8), srgb);
    }
    return decode(bytes, srgb, path);
}

scene::TextureDesc decode_image(std::span<const std::uint8_t> file, bool srgb, const std::string& name) {
    return scene::compact(decode(file, srgb, name));
}

}  // namespace sora::io::portable
