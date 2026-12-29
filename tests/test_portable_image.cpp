// The image reader of Linux against ImageIO: the same file gives the same texture.
#include "png_file.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include <jpeglib.h>

#include "io/portable_image.hpp"
#include "io/qoi.hpp"

using namespace sora;
using namespace sora::scene;

namespace {

namespace fs = std::filesystem;
fs::path directory;

std::string write(const std::string& name, const std::vector<std::uint8_t>& bytes) {
    const std::string path = (directory / name).string();
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return path;
}

std::vector<float> values(const TextureDesc& t) {
    std::vector<float> out;
    for (const Texel& x : texels(t)) out.insert(out.end(), {x.color.x, x.color.y, x.color.z, x.alpha});
    return out;
}

// `tolerance` is relative for values above one.
void same(const char* what, const TextureDesc& a, const TextureDesc& b, float tolerance) {
    CHECK(a.width == b.width && a.height == b.height);
    const std::vector<float> x = values(a), y = values(b);
    float worst = x.size() == y.size() ? 0.0f : 1e9f;
    for (std::size_t i = 0; i < x.size() && i < y.size(); ++i)
        worst = std::max(worst, std::abs(x[i] - y[i]) / std::max(1.0f, std::abs(y[i])));
    if (worst > tolerance) std::printf("%s: differs by %g\n", what, static_cast<double>(worst));
    CHECK(worst <= tolerance);
}

void compare(const std::string& path, float tolerance = 0.0f) {
    for (bool srgb : {true, false})
        same(path.c_str(), io::portable::load_image(path, srgb), io::load_image(path, srgb), tolerance);
}

void test_png_and_qoi() {
    // Every colour type at 8 and 16 bits, with and without a gAMA chunk.
    for (int color_type : {0, 2, 4, 6})
        for (double gamma : {0.0, 1.0, 0.45455}) {
            const int channels = color_type == 0 ? 1 : color_type == 2 ? 3 : color_type == 4 ? 2 : 4;
            std::vector<std::uint8_t> bytes;
            std::vector<std::uint16_t> wide;
            for (int i = 0; i < 6 * 5 * channels; ++i) {
                bytes.push_back(static_cast<std::uint8_t>(i * 37 + 11));
                wide.push_back(static_cast<std::uint16_t>(i * 4111 + 300));
            }
            compare(write("a.png", test::png_file(6, 5, 8, color_type, gamma, bytes)));
            const std::string deep = write("b.png", test::png_file(6, 5, 16, color_type, gamma, test::big_endian(wide)));
            // Data keep their numbers; colours are converted, by ImageIO with tables of its own.
            same("16 bit data", io::portable::load_image(deep, false), io::load_image(deep, false), 2e-6f);
            if (gamma != 0.45455)
                same("16 bit colours", io::portable::load_image(deep, true), io::load_image(deep, true), 2e-3f);
        }
    const std::vector<std::uint8_t> clear = {255, 0, 0, 0, 0, 128, 0, 7};
    const std::string qoi = (directory / "clear.qoi").string();
    io::write_qoi(qoi, 2, 1, clear);
    CHECK(io::portable::load_image(qoi, true).srgb8 == clear);
}

void test_hdr() {
    const auto file = [](const std::string& name, const std::string& size, std::vector<std::uint8_t> pixels) {
        const std::string head = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + size + "\n";
        pixels.insert(pixels.begin(), head.begin(), head.end());
        return write(name, pixels);
    };
    // Flat: two rows of two pixels, from the top.
    compare(file("flat.hdr", "-Y 2 +X 2", {128, 64, 32, 131, 0, 0, 0, 0, 200, 100, 50, 120, 255, 255, 255, 160}), 1e-6f);
    // Run-length encoded by channel: eight pixels, red as a run, the others literally or in two runs.
    std::vector<std::uint8_t> rle = {2, 2, 0, 8, 136, 200, 8, 10, 20, 30, 40, 50, 60, 70, 80, 132, 5, 132, 9, 136, 130};
    compare(file("rle.hdr", "-Y 1 +X 8", rle), 1e-6f);
    const auto image = io::portable::load_image((directory / "rle.hdr").string(), true);
    CHECK(image.linear.size() == 32 && image.linear[0] == std::ldexp(200.0f, 130 - 136));
    // Cut off, and a run past the end of a row.
    CHECK(test::throws([&] { io::portable::load_image(file("cut.hdr", "-Y 2 +X 2", {1, 2, 3, 4}), true); }));
    CHECK(test::throws([&] { io::portable::load_image(file("long.hdr", "-Y 1 +X 8", {2, 2, 0, 8, 137, 1}), true); }));
    CHECK(test::throws([&] { io::portable::load_image(file("huge.hdr", "-Y 1 +X 16385", {}), true); }));
}

std::vector<std::uint8_t> jpeg(std::uint32_t width, std::uint32_t height, int channels) {
    jpeg_compress_struct info{};
    jpeg_error_mgr errors{};
    info.err = jpeg_std_error(&errors);
    jpeg_create_compress(&info);
    unsigned char* buffer = nullptr;
    unsigned long size = 0;
    jpeg_mem_dest(&info, &buffer, &size);
    info.image_width = width;
    info.image_height = height;
    info.input_components = channels;
    info.in_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_set_defaults(&info);
    jpeg_set_quality(&info, 95, TRUE);
    jpeg_start_compress(&info, TRUE);
    std::vector<std::uint8_t> row(std::size_t{width} * static_cast<std::size_t>(channels));
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::size_t i = 0; i < row.size(); ++i) row[i] = static_cast<std::uint8_t>(i * 3 + y * 5);  // smooth
        JSAMPROW from = row.data();
        jpeg_write_scanlines(&info, &from, 1);
    }
    jpeg_finish_compress(&info);
    std::vector<std::uint8_t> out(buffer, buffer + size);
    jpeg_destroy_compress(&info);
    std::free(buffer);
    return out;
}

// Decoders may round the transform and the colours of JPEG differently.
void test_jpeg() {
    for (int channels : {1, 3}) {
        const std::vector<std::uint8_t> bytes = jpeg(32, 16, channels);
        compare(write("a.jpg", bytes), 8.0f / 255.0f);
        for (bool srgb : {true, false})
            same("jpeg in memory", io::portable::decode_image(bytes, srgb, "j"), io::decode_image(bytes, srgb, "j"),
                 8.0f / 255.0f);
    }
    std::vector<std::uint8_t> broken = jpeg(32, 16, 3);
    broken.resize(20);
    CHECK(test::throws([&] { io::portable::decode_image(broken, true, "broken"); }));
}

}  // namespace

int main() {
    std::string pattern = (fs::temp_directory_path() / "sora-image-XXXXXX").string();
    if (!mkdtemp(pattern.data())) return 1;
    directory = pattern;
    test_png_and_qoi();
    test_hdr();
    test_jpeg();
    fs::remove_all(directory);
    return test::finish();
}
